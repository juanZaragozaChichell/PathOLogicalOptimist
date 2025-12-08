r"""Optimization functions for propeller machining.

Built on top of :mod:`point_milling_frontend_meshes`,
:mod:`CylinderCollisionDetection_propeller`, and CMA-ES to optimize toolpaths
for the propeller geometry."""
main_folder = './'
print('empieza\n')
import numpy as np
from point_milling_frontend_meshes import *
from joblib import Parallel, delayed
import CylinderCollisionDetection_propeller as ccd
import cma
import math
from time import perf_counter as clock
import sys
from tqdm import tqdm
import trimesh
import os
print('paquetes cargados\n')

B = 0.3 # biggest side of the bounding square of the footpoint of the piece in m
physical_R = 0.01 # tool radius in m
R = physical_R/B
physical_tolerance = 5e-5 # machining tolerance in m
machining_tolerance = physical_tolerance/B
number_of_paths = 3
h = 0.1*R
m=0
max_K = 100
maximum_length = 100 # maximum total machining length
geometry_name = 'propeller'

body = trimesh.load('./models/propeller/body_for_machining.stl')
full = trimesh.load('./models/propeller/full_for_machining.stl')
blade = trimesh.load('./models/propeller/blade_for_machining.stl')

body_vertices, body_faces = body.vertices, body.faces
full_vertices, full_faces = full.vertices, full.faces
blade_vertices, blade_faces = blade.vertices, blade.faces

body_offset = body_vertices + m*body.vertex_normals
blade_offset = blade_vertices + m*blade.vertex_normals

def head_collisions(machining_object):
    r"""Detect head collisions against the propeller body."""
    mesh, scene = pickable_to_mesh([body_vertices, body_faces])
    mesh.compute_vertex_normals()
    angles = np.linspace(0.01*np.pi*2, 0.99*np.pi*2, 100)
    times = np.linspace(0.01,0.99,50)
    discretized_envelopes = np.array([
                env.value_at(angles, times, method='whole_envelope')
                for env in machining_object.envelopes])
    discretized_envelopes = discretized_envelopes.reshape(-1,3)
    mask = np.isnan(discretized_envelopes).any(axis = 1)
    discretized_envelopes = discretized_envelopes[~mask]
    footpoints_triangles_and_such = scene.compute_closest_points(
        discretized_envelopes.astype(np.float32))
    footpoints = footpoints_triangles_and_such['points'].numpy()
    triangles = footpoints_triangles_and_such['primitive_ids'].numpy()
    distances = np.linalg.norm(footpoints - discretized_envelopes, axis = 1)
    footpoints_tool_side = np.einsum('ij,ij->i', 
                                        np.asarray(mesh.triangle_normals)[triangles], 
                                        discretized_envelopes.astype(np.float32) - footpoints)
    distances *= np.sign(footpoints_tool_side)
    is_safe = distances>-machining_tolerance
    if np.all(is_safe):
        score = 0
    else:
        score = 1e10
    return score

def shank_collision_with_blade(machining_object):
    r"""Detect shank collisions against the propeller blade mesh."""
    full_mesh, full_scene = pickable_to_mesh([blade_vertices, blade_faces])
    shanks = machining_object.discrete_shanks_vectorized(n_shanks = 200, distance = 2*(1+np.sqrt(5)))
    mask = ~np.isnan(shanks).any(axis=(1, 2))

    shanks = shanks[mask]
    shanksObject = ccd.MultipleCylinders(
                    set_of_cylinders = shanks,
                    mesh = full_mesh,
                    scene = full_scene,
                    R = machining_object.R)
    
    iteracion, information_matrix = shanksObject.collision_detection_no_gaps()

    if hasattr(information_matrix, 'colliding_ids'):
        is_collision = len(information_matrix.colliding_ids()) > 0
    else:
        is_collision = np.any(information_matrix[:, 0])
    if is_collision:
        collision_score = 1e10
        return information_matrix, collision_score
    else:
        collision_score = 0
    return collision_score

def shank_collision_with_body(machining_object):
    r"""Detect shank collisions against the propeller body mesh."""
    full_mesh, full_scene = pickable_to_mesh([body_vertices, body_faces])
    shanks = machining_object.discrete_shanks_vectorized(n_shanks = 200, distance = 2*(1+np.sqrt(5)))
    mask = ~np.isnan(shanks).any(axis=(1, 2))

    shanks = shanks[mask]
    shanksObject = ccd.MultipleCylinders(
                    set_of_cylinders = shanks,
                    mesh = full_mesh,
                    scene = full_scene,
                    R = machining_object.R)
    
    iteracion, information_matrix = shanksObject.collision_detection_no_gaps_not_inside()

    if hasattr(information_matrix, 'colliding_ids'):
        is_collision = len(information_matrix.colliding_ids()) > 0
    else:
        is_collision = np.any(information_matrix[:, 0])
    if is_collision:
        collision_score = 1e10
    else:
        collision_score = 0
    return collision_score

def collision_score(machining_object):
    r"""Aggregate collision score from head and shank checks."""
    head = head_collisions(machining_object)
    shank = shank_collision_with_body(machining_object) + shank_collision_with_blade(machining_object)
    return shank + head

def _score(col_score, machining_error_normalized, max_scaler, total_curves_length, K, maximum_length):
    r"""Encapsulate the objective function score calculation."""
    machining_score = K*(machining_error_normalized + np.exp(max_scaler))
    time_score = (max_K - K)*(total_curves_length/maximum_length)
    score = col_score + machining_score + time_score
    return score

def objective_function_information(solution, K, maximum_length):
    r"""Return the objective function score and auxiliary metrics."""
    matrices = [solution[0], solution[1], solution[2]]
    machining_object.matrices = matrices
    errors_per_vertex = machining_object.error_measure_per_vertex()
    min_error, max_error = errors_per_vertex.min(), errors_per_vertex.max()
    mask_gauging_values = errors_per_vertex < -machining_object.machining_tolerance
    errors_per_vertex[mask_gauging_values] = -1000*errors_per_vertex[mask_gauging_values]
    col_score = collision_score(machining_object)
    n_passes = len(machining_object.envelopes)
    total_curves_length = np.array([env.length_of_contact_line for env in machining_object.envelopes]).sum()
    machining_error_normalized = errors_per_vertex.sum()/(machining_object.machining_tolerance * len(machining_object.mesh.vertices))
    max_scaler = np.min([10, errors_per_vertex.max()])
    score = _score(col_score, machining_error_normalized, max_scaler, total_curves_length, K, maximum_length)
    points_within_tolerance = errors_per_vertex[np.abs(errors_per_vertex) < machining_object.machining_tolerance]
    ratio = len(points_within_tolerance)/len(errors_per_vertex)
    return (score, col_score, min_error, max_error, total_curves_length, n_passes, ratio)
def objective_function(solution, K, maximum_length):
    r"""Objective function to optimize. Returns only the score."""
    return objective_function_information(solution, K, maximum_length)[0]

def vector_to_segment(vector, segment):
    r"""Send each element of ``vector`` to its value inside ``segment`` by linear interpolation."""
    a,b = segment
    return (1-vector)*a + vector*b

bound_phi   = [0, np.pi]
bound_theta = [0, 0.25*np.pi]
bound_G     = [0, 3] # not sure about this one but should work

def transform(scaled_solution):
    r"""Map a scaled solution vector into physical matrices."""
    n_control_points = 4
    sol_G = vector_to_segment(scaled_solution[: 16], bound_G).reshape(n_control_points,n_control_points)
    sol_phi = vector_to_segment(scaled_solution[16 : 32], bound_phi).reshape(n_control_points,n_control_points)
    sol_theta = vector_to_segment(scaled_solution[32:48], bound_theta).reshape(n_control_points,n_control_points)
    real_solution = [sol_G, sol_phi, sol_theta]

    return real_solution

def segment_to_vector(segment_values, bounds):
    r"""Normalize segment values into the unit hypercube given bounds."""
    min_bound, max_bound = bounds
    vector = (segment_values - min_bound)/(max_bound - min_bound)
    return vector

def save_solution(solution,folder_to_store, is_good, score = np.inf, iteration = None):
    r"""Save a solution, tagging failures and optional iteration."""
    if not os.path.exists(folder_to_store):
        os.makedirs(folder_to_store)

    matrices = [solution[0], solution[1], solution[2]]
    mat_G, mat_phi, mat_theta = matrices
    sscore = np.array(score)
    if is_good:
        final_part = '.npy'
    else:
        final_part = '_fail.npy'
    if iteration is not None:
        final_part = '_iter_' + str(iteration) + final_part
    things_to_store = [mat_phi, mat_theta, mat_G, sscore]
    their_names = ['phi', 'theta', 'G','score' ]
    for matriz, nombre in zip(things_to_store, their_names):
        file_path = folder_to_store + nombre + final_part
        np.save(file_path, matriz)

def print_information(best_score, col_score, min_error, max_error, ratio_tolerance, curves_length, number_of_paths, computing_time):
    '''
    Auxiliar function for printing the information during the optimizaiton process
    '''
    print(f'\t best score = {best_score}\n')
    print(f'\t col_score = {col_score}\n')
    print(f'\t min_error = {min_error}\n')
    print(f'\t max_error = {max_error}\n')
    print(f'\t ratio points in tolerance = {ratio_tolerance}\n')
    print(f'\t curves length = {curves_length}\n')
    print(f'\t number_of_paths = {number_of_paths}\n')
    print(f'\t took {computing_time} seconds to compute\n')

G = np.array([
    [3,3,3,3],
    [2,2,2,2],
    [1,1,1,1],
    [0,0,0,0]
])
G = np.flip(G)
phi = 0.5*np.pi*np.ones((4,4)) # equivalent to pi/2
theta = 0.203*np.pi*np.ones((4,4))

matrices = [G, phi, theta]
initial_G = segment_to_vector(segment_values=G.flatten(), bounds=bound_G)
initial_phi = segment_to_vector(segment_values=phi.flatten(), bounds=bound_phi)
initial_theta = segment_to_vector(segment_values=theta.flatten(), bounds=bound_theta)

initial_vector1 = np.array([initial_G, initial_phi, initial_theta]).reshape(-1)
initial_vector2 = np.random.rand(len(initial_vector1))
initial_vectors = {'initial_vector1':initial_vector1, 'initial_vector2':initial_vector2}

print('machining object definido\n')

seed = 8
popsize=48 # population size of each generation
xdim=int(3*4*4) # number of variables to optimize: 3 four by four matrices plus the number of paths
maxfeval=int(2*xdim) # maximum number of evaluations
K = 80
center = 0.5*np.array([1,1])
for number_of_passes in [10]:
    matrices = [G, phi, theta]
    machining_object = MachiningParametersMesh(R = R,
                                    m =m,
                                    triangle_mesh = blade,
                                    center=center,
                                    matrices = matrices,
                                    number_of_paths= number_of_passes,
                                    h = h,
                                    surfaces_resolution = 75,
                                    machining_tolerance = machining_tolerance,
                                    shank_length = 2*(1+np.sqrt(5)),
                                    n_shanks = 10)
    maximum_length = 3*number_of_passes
    for initial_vector_key in initial_vectors:
        folder_to_store = main_folder + geometry_name + '/' + initial_vector_key + '/K' + str(K) +'/n_passes_' + str(number_of_passes) + '/'
    
        if initial_vector_key == 'initial_vector2':
            pass
        else:
            print(f'Starts initial_vector = {initial_vector_key} for K={K}\n')
            initial_G = segment_to_vector(segment_values=G.flatten(), bounds=bound_G)
            initial_phi = segment_to_vector(segment_values=phi.flatten(), bounds=bound_phi)
            initial_theta = segment_to_vector(segment_values=theta.flatten(), bounds=bound_theta)
            initial_vector1 = np.array([initial_G, initial_phi, initial_theta]).reshape(-1)
            best_solution = None
            best_score = math.inf

            es = cma.CMAEvolutionStrategy(initial_vector1, 0.01,
                                        inopts={'bounds': [0, 1],
                                                'seed':seed,
                                                'maxiter':1e9,
                                                'maxfevals':maxfeval,
                                                'popsize':popsize})
            iteracion = -1          
            print('COMIENZA EL BUCLEEEE!!!\n')
            max_error = 1
            while not es.stop() and max_error > machining_object.machining_tolerance:

                scaled_solutions = es.ask()
                iteracion+=1
                print(f'iteracion = {iteracion},  best_score =  {best_score} \n')
                tic = clock()
                real_solutions=[transform(i) for i in scaled_solutions]
                try:
                    list_scores = Parallel(n_jobs=-1, timeout = 60)(delayed(objective_function)(sol,K, maximum_length) for sol in real_solutions)
                except:
                    list_scores = []
                    print('\t dentro del primer except\n')
                    for sol in tqdm(real_solutions):
                            try:
                                score = objective_function(sol,K, maximum_length)
                                list_scores.append(score)
                            except:
                                print('\t dentro del segundo except')
                                save_solution(solution = best_solution, folder_to_store = folder_to_store, is_good = True, score = best_score, iteration = iteracion)
                                save_solution(solution = sol, folder_to_store = folder_to_store, is_good = False, iteration = iteracion)
                                print('Something went wrong\n')
                                sys.exit(0) # exiting the program to make sure that we are not producing any more matrices than needed.

                es.tell(scaled_solutions, list_scores)
                solution=transform(es.result.xbest)
                score, col_score, min_error, max_error, total_curves_length, n_passes, ratio = objective_function_information(solution,K, maximum_length)
                
                
                if score < best_score:
                    best_score=score
                    best_solution=solution 
                    mat_G, mat_phi, mat_theta = best_solution
                    tac = clock()
                    print_information(best_score, col_score, min_error, max_error, ratio,total_curves_length, n_passes, tac - tic)
                
            save_solution(solution = best_solution, folder_to_store = folder_to_store, is_good = True, score = best_score)

            print(f'I am done with initial_vector = {initial_vector_key} for n_paths={number_of_passes}\n')
