r"""Optimization functions for cavity machining.

Built on top of :mod:`point_milling_frontend`, :mod:`CylinderCollisionDetection`,
and CMA-ES to optimize toolpaths for the cavity surface."""
main_folder = './'
print('empieza\n')
import numpy as np
from point_milling_frontend import *
from joblib import Parallel, delayed
import CylinderCollisionDetection as ccd
import cma
import math
from time import perf_counter as clock
import sys
from tqdm import tqdm
import os
import trimesh

print('paquetes cargados\n')
max_K = 100
maximum_length = 20 # maximum total machining length

B = 0.2 # biggest side of the bounding square of the footpoint of the piece in m
physical_R = 0.01 # tool radius in m
R = physical_R/B
physical_tolerance = 5e-5 # machining tolerance in m
machining_tolerance = physical_tolerance/B
m = 0.2*R # offsetting distance. This one is toroidal cutter.
h = 0.75*R # how much space we leave for the cuts!
number_of_paths = 3
cavity = trimesh.load_mesh('./models/cavity/cavity.stl')
cavity_vertices, cavity_triangles, cavity_vertex_normals = cavity.vertices, cavity.faces, cavity.vertex_normals

offset_vertices = cavity_vertices -m*cavity.vertex_normals

def collision_score(machining_object):
    r"""Detect whether ``machining_object`` is colliding.

    Parameters
    ----------
    machining_object : MachiningParameters
        Machining setup whose discretized shanks are checked against the offset cavity mesh.

    Returns
    -------
    float
        ``1e6`` when a collision is detected, otherwise ``0``.
    """
    mesh_cavity, scene_cavity = pickable_to_mesh([offset_vertices, cavity_triangles])
    shanksObject = ccd.MultipleCylinders(
        set_of_cylinders=machining_object.discrete_shanks_vectorized(n_shanks=200, distance=2*(1+np.sqrt(5))),
        mesh=mesh_cavity,
        scene=scene_cavity,
        R=machining_object.R)
    
    iteracion, information_matrix = shanksObject.collision_detection_no_gaps()

    is_collision = len(information_matrix.colliding_ids()) > 0
    if is_collision:
        collision_score = 1e6
    else:
        collision_score = 0
    return collision_score

def _score(col_score, machining_error_normalized, max_scaler, total_curves_length, K, maximum_length):
    r"""Encapsulate the objective function score calculation.

    Parameters
    ----------
    col_score : float
        Collision score.
    machining_error_normalized : float
        Normalized machining error.
    max_scaler : float
        Maximum error scaler.
    total_curves_length : float
        Total length of the machining curves.
    K : float
        Weighting factor for the machining score.
    maximum_length : float
        Maximum admissible length of machining curves.

    Returns
    -------
    score : float
        Computed score.
    """
    machining_score = K*(machining_error_normalized + np.exp(max_scaler))
    time_score = (max_K - K)*(total_curves_length/maximum_length)
    score = col_score + machining_score + time_score
    return score

def objective_function_information(solution, K, maximum_length):
    r"""Return the objective function score and auxiliary metrics.

    Parameters
    ----------
    solution : list of 3 4x4 np.ndarray
        Candidate solution matrices ``[G, phi, theta]``.
    K : float
        Weighting factor for the machining score.
    maximum_length : float
        Maximum admissible length of machining curves.

    Returns
    -------
    score : float
        Computed score (output of :func:`_score`).
    col_score : float
        Collision score (output of :func:`collision_score`).
    min_error : float
        Minimum machining error per vertex.
    max_error : float
        Maximum machining error per vertex.
    total_curves_length : float
        Total length of the machining curves.
    n_passes : int
        Number of machining passes.
    ratio : float
        Ratio of machined points within tolerance.
    """
    matrices = [solution[0], solution[1], solution[2]]
    machining_object.matrices = matrices
    errors_per_vertex = machining_object.error_measure_per_vertex()
    min_error, max_error = errors_per_vertex.min(), errors_per_vertex.max()
    mask_gauging_values = errors_per_vertex < -machining_object.machining_tolerance
    errors_per_vertex[mask_gauging_values] = -1000*errors_per_vertex[mask_gauging_values]
    col_score = collision_score(machining_object)
    n_passes = len(machining_object.envelopes)
    total_curves_length = np.array([env.length_of_contact_line for env in machining_object.envelopes]).sum()
    machining_error_normalized = errors_per_vertex.sum()/(machining_object.machining_tolerance * len(machining_object.surface_vertices))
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
bound_theta = [0, 0.5*np.pi]
bound_G     = [0, 3] # not sure about this one but should work

def transform(scaled_solution):
    n_control_points = 4
    sol_G = vector_to_segment(scaled_solution[: 16], bound_G).reshape(n_control_points,n_control_points)
    sol_phi = vector_to_segment(scaled_solution[16 : 32], bound_phi).reshape(n_control_points,n_control_points)
    sol_theta = vector_to_segment(scaled_solution[32:48], bound_theta).reshape(n_control_points,n_control_points)
    real_solution = [sol_G, sol_phi, sol_theta]

    return real_solution

def segment_to_vector(segment_values, bounds):
    min_bound, max_bound = bounds
    vector = (segment_values - min_bound)/(max_bound - min_bound)
    return vector

def save_solution(solution,folder_to_store, is_good, score = np.inf, iteration = None):
    r"""Save a solution, tagging failures and optional iteration."""
    if not os.path.exists(folder_to_store):
        os.makedirs(folder_to_store)

    matrices = [solution[0], solution[1], solution[2]]
    machining_object.matrices = matrices
    mat_G, mat_phi, mat_theta = matrices
    sscore = np.array(score)
    if is_good:
        final_part = '.npy'
    else:
        final_part = '_fail.npy'
    if iteration is not None:
        final_part = '_iter_' + str(iteration) + final_part
    things_to_store = [Qs_dict[Q], mat_phi, mat_theta, mat_G, sscore]
    their_names = ['Q','phi', 'theta', 'G','score' ]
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


print('funciones definidas\n')
seed=2 # seed for optimization. Needs to be >=3
np.random.seed(seed)

Qs = []
Q = np.tensordot(np.array([0,-0.1, 0.1, 0]), np.array([1,1,1,1]), axes=0)
Qs.append(Q)
Q = 0.1*np.array([[0,2,-2,0], [1,0, 0, 1], [-1,1, 0.5, 1], [0,0,0,0]])
Q = Q+Q.T
Qs.append(Q)
Q = np.array([0*np.ones(4), 1.5*np.ones(4), -1.5*np.ones(4), 0.5*np.ones(4)])
Q = Q + 0.5*np.random.rand(4,4)
Q = 0.3*Q
Qs.append(Q)
names  = ['flying_carpet', 'manta_ray', 'cavity']
Qs_dict = {name:Q for name,Q in zip(names, Qs)}

G = (1/3)*np.array([[0,0,0,0], [1,1,1,1], [2,2,2,2], [3,3,3,3]])
phi = 0.5*np.pi*np.ones((4,4))
theta = 0.45*np.pi*np.ones((4,4))
matrices = [G, phi, theta]

initial_G = segment_to_vector(segment_values=G.flatten(), bounds=bound_G)
initial_phi = segment_to_vector(segment_values=phi.flatten(), bounds=bound_phi)
initial_theta = segment_to_vector(segment_values=theta.flatten(), bounds=bound_theta)

initial_vector1 = np.array([initial_G, initial_phi, initial_theta]).reshape(-1)
initial_vector2 = np.random.rand(len(initial_vector1))

initial_vectors = {'initial_vector1':initial_vector1, 'initial_vector2':initial_vector2}

for Q in tqdm(['flying_carpet']):
    seed = 8
    popsize=48 # population size of each generation
    xdim=int(3*4*4) # number of variables to optimize: 3 four by four matrices plus the number of paths
    maxfeval=int(200*xdim) # maximum number of evaluations
    K = 60
    for number_of_passes in [10, 20, 40]:
        matrices = [G, phi, theta]
        machining_object = MachiningParameters( R,
                                        m,
                                        Qs_dict[Q], 
                                        matrices=matrices,
                                        number_of_paths = number_of_passes,
                                        h = h,
                                        surfaces_resolution=75, 
                                        machining_tolerance=machining_tolerance
                                        )
        maximum_length = 3*number_of_passes

        print('machining object definido\n')
        for initial_vector_key in tqdm(initial_vectors):
            folder_to_store = main_folder +str(Q) + '/' + initial_vector_key + '/K' + str(K) +'/n_passes_' + str(number_of_passes)+'/'
        
            if initial_vector_key == 'initial_vector2':
                pass
            else:
                print(f'Starts {Q} and initial_vector = {initial_vector_key} for n_passes={number_of_passes}\n')
                initial_vector = initial_vectors[initial_vector_key]
                best_solution = None
                best_score = math.inf

                es = cma.CMAEvolutionStrategy(initial_vector, 0.01,
                                            inopts={'bounds': [0, 1],
                                                    'seed':seed,
                                                    'maxiter':1e9,
                                                    'maxfevals':maxfeval,
                                                    'popsize':popsize})
                iteracion = -1          
                solucion_fallida = []
                print('COMIENZA EL BUCLEEEE!!!\n')
                max_error = 1
                while not es.stop() and max_error > machining_object.machining_tolerance:

                    scaled_solutions = es.ask()
                    iteracion+=1
                    print(f'iteracion = {iteracion},  best_score =  {best_score} \n')
                    tic = clock()
                    real_solutions=[transform(i) for i in scaled_solutions]
                    try:
                        list_scores = Parallel(n_jobs=-1, timeout = 30)(delayed(objective_function)(sol,K, maximum_length) for sol in real_solutions)
                    except:
                        list_scores = []
                        print('\t dentro del primer except\n')
                        for j, sol in enumerate(real_solutions):
                            try:
                                score = objective_function(sol, K, maximum_length)
                                list_scores.append(score)
                                print(f'\t len of list_scores = {len(list_scores)}\n')
                            except:
                                print('\t dentro del segundo except')
                                save_solution(solution = best_solution, folder_to_store = folder_to_store, is_good = True, score = best_score, iteration = iteracion)
                                save_solution(solution = sol, folder_to_store = folder_to_store, is_good = False, iteration = iteracion)
                                print('Something went wrong\n')
                                sys.exit(0) # exiting the program to make sure that we are not producing any more matrices than needed.

                    es.tell(scaled_solutions, list_scores)
                    solution=transform(es.result.xbest)
                    score, col_score, min_error, max_error, total_curves_length, n_passes, ratio_tolerance = objective_function_information(solution, K, maximum_length)
                    
                    if score < best_score:
                        best_score=score
                        best_solution=solution 
                        mat_G, mat_phi, mat_theta = best_solution
                        tac = clock()
                        print_information(best_score, col_score, min_error, max_error, ratio_tolerance,
                                          total_curves_length, n_passes, tac - tic)
                    
                save_solution(solution = best_solution, folder_to_store = folder_to_store, is_good = True, score = best_score)

                print(f'I am done with {Q} and initial_vector = {initial_vector_key} for n_paths={number_of_passes}\n')
