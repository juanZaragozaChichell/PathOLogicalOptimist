r"""Optimization functions for Pareto front search.

This script contains the functions used during the optimization process.
It is built on top of the :mod:`point_milling_frontend` and
:mod:`CylinderCollisionDetection` modules and relies on the CMA-ES algorithm.
"""


main_folder = '/Users/jzaragoza/PhD/Codes/cluster_files/manta_ray_analyze_K/'
print('start\n')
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

print('packages loaded\n')
max_K = 100
maximum_length = 20 # maximum total machining length

# Bounds for the variables rotation (phi), tilt (theta) and G surface (G)
bound_phi   = [0, np.pi]
bound_theta = [-0.25*np.pi, 0.25*np.pi]
bound_G     = [0, 3] # not sure about this one but should work
#%% Previous functions
def collision_score(machining_object):
    r"""Detect whether ``machining_object`` is colliding.

    Parameters
    ----------
    machining_object : MachiningParameters
        Machining setup whose discretized shanks are checked against the offset mesh.

    Returns
    -------
    float
        ``1e6`` when a collision is detected, otherwise ``0``.
    """
    mesh, scene = pickable_to_mesh([machining_object.offset_vertices, machining_object.offset_triangles])
    shanksObject = ccd.MultipleCylinders(
                    set_of_shanks=machining_object.discrete_shanks_vectorized(n_shanks = 200),
                    mesh=mesh,
                    scene = scene,
                    R = machining_object.R)
    
    iteration_count, information_matrix = shanksObject.collision_detection_no_gaps()

    is_collision = len(information_matrix.collision_indices) > 0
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

    Notes
    -----
    The score follows
    ``score = col_score + K * (machining_error_normalized + exp(max_scaler)) + (max_K - K) * (total_curves_length / maximum_length)``.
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
    # ratio of machined points
    points_within_tolerance = errors_per_vertex[np.abs(errors_per_vertex) < machining_object.machining_tolerance]
    ratio = len(points_within_tolerance)/len(errors_per_vertex)
    return (score, col_score, min_error, max_error, total_curves_length, n_passes, ratio)

def objective_function(solution, K, maximum_length):
    r"""Objective function to optimize. Returns only the score.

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
        Computed score.
    """
    return objective_function_information(solution, K, maximum_length)[0]

def vector_to_segment(vector, segment):
    r"""Send each element of ``vector`` to its value inside ``segment`` by linear interpolation.

    Parameters
    ----------
    vector : np.ndarray
        Input vector with values in ``[0, 1]``.
    segment : list or tuple of two floats
        Segment ``[a, b]`` to map the vector values to.

    Returns
    -------
    mapped_vector : np.ndarray
        Vector with values mapped to the segment ``[a, b]``.
    """
    a,b = segment
    return (1-vector)*a + vector*b

def transform(scaled_solution):
    r"""Transform a scaled solution vector into the real solution matrices.

    Parameters
    ----------
    scaled_solution : np.ndarray
        Scaled solution vector with values in ``[0, 1]``.

    Returns
    -------
    real_solution : list of 3 4x4 np.ndarray
        Real solution matrices ``[G, phi, theta]``.
    """
    n_control_points = 4
    sol_G = vector_to_segment(scaled_solution[: 16], bound_G).reshape(n_control_points,n_control_points)
    sol_phi = vector_to_segment(scaled_solution[16 : 32], bound_phi).reshape(n_control_points,n_control_points)
    sol_theta = vector_to_segment(scaled_solution[32:48], bound_theta).reshape(n_control_points,n_control_points)
    real_solution = [sol_G, sol_phi, sol_theta]

    return real_solution

def segment_to_vector(segment_values, bounds):
    r"""Transform segment values into a vector with values in ``[0, 1]`` by linear interpolation.

    Parameters
    ----------
    segment_values : np.ndarray
        Input segment values.
    bounds : list or tuple of two floats
        Bounds ``[min_bound, max_bound]`` of the segment.

    Returns
    -------
    vector : np.ndarray
        Vector with values in ``[0, 1]``.
    """
    min_bound, max_bound = bounds
    vector = (segment_values - min_bound)/(max_bound - min_bound)
    return vector

def save_solution(solution,folder_to_store, is_good, score = np.inf):
    r"""Save a solution with a suffix indicating whether the process failed.

    Parameters
    ----------
    solution : list of 3 4x4 np.ndarray
        Candidate solution matrices ``[G, phi, theta]``.
    folder_to_store : str
        Folder path to store the solution.
    is_good : bool
        Flag indicating if the solution is good (*True*) or failed (*False*).
    score : float, optional
        Score of the solution (default is ``np.inf``).
    """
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
    # save the matrix to the file
    things_to_store = [Qs_dict[Q], mat_phi, mat_theta, mat_G, sscore]
    their_names = ['Q','phi', 'theta', 'G','score' ]
    for matrix_value, name in zip(things_to_store, their_names):
        file_path = folder_to_store + name + final_part
        np.save(file_path, matrix_value)

def print_information(best_score, col_score, min_error, max_error, ratio_tolerance, curves_length, number_of_paths, computing_time):
    r"""Helper for printing optimization diagnostics.

    Parameters
    ----------
    best_score : float
        Best score found so far.
    col_score : float
        Collision score.
    min_error : float
        Minimum machining error per vertex.
    max_error : float
        Maximum machining error per vertex.
    ratio_tolerance : float
        Ratio of machined points within tolerance.
    curves_length : float
        Total length of the machining curves.
    number_of_paths : int
        Number of machining passes.
    computing_time : float
        Time taken to compute the current iteration.
    """
    print(f'\t best score = {best_score}\n')
    print(f'\t col_score = {col_score}\n')
    print(f'\t min_error = {min_error}\n')
    print(f'\t max_error = {max_error}\n')
    print(f'\t ratio points in tolerance = {ratio_tolerance}\n')
    print(f'\t curves length = {curves_length}\n')
    print(f'\t number_of_paths = {number_of_paths}\n')
    print(f'\t took {computing_time} seconds to compute\n')


print('functions defined\n')

B = 0.1 # biggest side of the bounding square of the footpoint of the piece in m
physical_R = 0.01 # tool radius in m
R = physical_R/B
physical_tolerance = 5e-5 # machining tolerance in m
machining_tolerance = physical_tolerance/B
m = 0 # offsetting distance. Set to 0 because we are considering flat-end milling
h = 0.5*R # how much space we leave for the cuts!
number_of_paths = 6
seed=2 # seed for optimization. Needs to be >=3
np.random.seed(seed)


#%% different surfaces to optimize
Qs = []
Q = 0.3*np.random.rand(4,4)
Qs.append(Q)
#######################
Q = 0.1*np.array([[0,2,-2,0], [1,0, 0, 1], [-1,1, 0.5, 1], [0,0,0,0]])
Q = Q+Q.T
Qs.append(Q)
#######################
Q = np.array([0*np.ones(4), 1.5*np.ones(4), -1.5*np.ones(4), 0.5*np.ones(4)])
Q = Q + 0.5*np.random.rand(4,4)
Q = 0.3*Q
Qs.append(Q)
names  = ['flying_carpet', 'manta_ray', 'cavity']
Qs_dict = {name:Q for name,Q in zip(names, Qs)}

#%% Machining Object Declaration

# initial vectors
# we only allow for isolines and random vector for comparison
G = (1/3)*np.array([[0,0,0,0], [1,1,1,1], [2,2,2,2], [3,3,3,3]]).T
phi = 0.5*np.pi*np.ones((4,4))
theta = np.load('./approximated_tilt_manta_ray_10_passes.npy')
print('theta', theta)
matrices = [G, phi, theta]

initial_G = segment_to_vector(segment_values=G.flatten(), bounds=bound_G)
initial_phi = segment_to_vector(segment_values=phi.flatten(), bounds=bound_phi)
initial_theta = segment_to_vector(segment_values=theta.flatten(), bounds=bound_theta)
initial_theta[initial_theta>1] = 1
initial_vector1 = np.array([initial_G, initial_phi, initial_theta]).reshape(-1)
initial_vector2 = np.random.rand(len(initial_vector1))

initial_vectors = {'initial_vector1':initial_vector1, 'initial_vector2':initial_vector2}

for Q in tqdm(['manta_ray']):
    #%% Optimization process
    seed = 8
    popsize=48 # population size of each generation
    xdim=int(3*4*4) # number of variables to optimize: 3 four by four matrices
    maxfeval=int(200*xdim) # maximum number of evaluations
    #! the actual final number of total evaluations is maxfeval/popsize
    
    number_of_passes = 10
    for K in [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]:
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

        print('machining object defined\n')
        for initial_vector_key in tqdm(initial_vectors):
            folder_to_store = main_folder +'K' + str(K) +'/'
        
            if initial_vector_key == 'initial_vector2':
                # right now we only worry about the first vector
                # we will deal with the second later on
                pass
            else:
                print(f'Starts {Q} and initial_vector = {initial_vector_key} for n_passes={number_of_passes}\n')
                initial_vector = initial_vectors[initial_vector_key]
                # Initializations.
                best_solution = None # best solution found
                best_score = math.inf # score of the best solution
                # Apply CMA-ES algorithm for solution search.

                es = cma.CMAEvolutionStrategy(initial_vector, 0.01,
                                            inopts={'bounds': [0, 1],
                                                    'seed':seed,
                                                    'maxiter':1e9,
                                                    'maxfevals':maxfeval,
                                                    'popsize':popsize})
                iteration_count = -1          
                failed_solution = []
                # number_of_paths_matrices = []
                #log_file.write('THE LOOP BEGINS!!!\n')
                print('THE LOOP BEGINS!!!\n')
                max_error = 1
                while not es.stop() and max_error > machining_object.machining_tolerance:

                    # Build population.
                    scaled_solutions = es.ask()
                    iteration_count+=1
                    print(f'iteration = {iteration_count},  best_score =  {best_score} \n')
                    tic = clock()
                    # Transform the scaled values of the variables to the real values.
                    real_solutions=[transform(i) for i in scaled_solutions]
                    try:
                        list_scores = Parallel(n_jobs=-1, timeout = 30)(delayed(objective_function)(sol,K, maximum_length) for sol in real_solutions)
                    except:
                        list_scores = []
                        print('\t inside the first except\n')
                        for j, sol in enumerate(real_solutions):
                            try:
                                score = objective_function(sol, K, maximum_length)
                                list_scores.append(score)
                                print(f'\t len of list_scores = {len(list_scores)}\n')
                            except:
                                print('\t inside the second except')
                                # this saves the best one so far
                                save_solution(solution = best_solution, folder_to_store = folder_to_store, is_good = True, score = best_score)
                                # now let's save the one that fails for retrieving purposes
                                save_solution(solution = sol, folder_to_store = folder_to_store, is_good = False)
                                print('Something went wrong\n')
                                sys.exit(0) # exiting the program to make sure that we are not producing any more matrices than needed.

                    es.tell(scaled_solutions, list_scores)
                    # Update best solution found.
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

                print(f'I am done with {K}\n')
