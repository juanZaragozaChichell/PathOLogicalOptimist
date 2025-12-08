r"""
Collision detection routines for cylinders/cylinders against arbitrary triangle meshes (propeller variant).
This adapts the SPM2024 collision machinery to meshes that are not confined to the unit square.

Modules:
- numpy: For numerical operations.
"""
import numpy as np

# index columns for information_matrix
index_of_is_cylinder_colliding = 0
index_of_cylinder_index = 1
index_of_bottom = 2
index_of_top = 3
index_of_list_of_points_in_cylinder = 4
index_of_list_of_footpoints = 5
index_of_list_of_safe_distances = 6
index_of_collision_indices = 7
index_of_list_of_iterations = 8

#####################
#  previous functions
#####################

def signs_points_to_surface(points, footpoints, vectors):
    r"""
    Determine on which side of a surface points lie.

    Computes the sign of the dot product between ``points - footpoints`` and
    the surface normals at the footpoints, telling whether each point is above,
    below, or on the local tangent plane. Uses vectorized NumPy operations to
    handle many points efficiently.

    Parameters
    ----------
    points : np.ndarray
        Array of shape ``(n, 3)`` with the coordinates of the query points.
    footpoints : np.ndarray
        Array of shape ``(n, 3)`` with the closest points on the surface,
        paired with each element of ``points``.
    vectors : np.ndarray
        Array of shape ``(n, 3)`` containing the surface normal at each
        footpoint.

    Returns
    -------
    np.ndarray
        One-dimensional array of shape ``(n,)`` with the sign of the dot
        product between ``points - footpoints`` and ``vectors``:

        - ``+1`` when the point lies in the direction of the normal (above),
        - ``-1`` when it lies on the opposite side (below),
        - ``0`` when it is exactly on the surface.
    """
    return np.sign(np.einsum('ij,ij->i', vectors, points-footpoints)) # checks plane side but faster!


class MultipleCylinders:
    r"""
    Collision detection manager for sets of cylinders/cylinders against a triangle mesh.

    Parameters
    ----------
    set_of_cylinders : np.ndarray
        Array of shape ``(N, 2, 3)`` with bottom and top points describing each cylinder axis.
    mesh : open3d.geometry.TriangleMesh
        Mesh potentially intersecting the cylinders.
    scene : open3d.t.geometry.RaycastingScene
        Raycasting scene built from the mesh, used to query closest points.
    R : float
        Radius of every cylinder.

    Attributes
    ----------
    bottoms : np.ndarray
        Starting points of each cylinder.
    tops : np.ndarray
        Ending points of each cylinder.
    axis_vector : np.ndarray
        Direction vectors from top to bottom for every cylinder.
    L : float
        Length of the axis vector (assumed uniform across cylinders).
    unitary_vectors : np.ndarray
        Normalized axis vectors for each cylinder.
    """

    def __init__(self, set_of_cylinders, mesh, scene, R):
        r"""
        Initialize the collision manager with cylinder geometry and mesh context.

        Parameters
        ----------
        set_of_cylinders : np.ndarray
            Array of shape ``(N, 2, 3)`` where each row stores the bottom and
            top points of a cylinder.
        mesh : open3d.geometry.TriangleMesh
            Triangle mesh to test collisions against.
        scene : open3d.t.geometry.RaycastingScene
            Raycasting scene built from ``mesh`` for closest-point queries.
        R : float
            Radius of the cylinders, defining the safety envelope around each axis segment.

        Attributes
        ----------
        bottoms : np.ndarray
            Bottom points of each cylinder (from ``set_of_cylinders``).
        tops : np.ndarray
            Top points of each cylinder (from ``set_of_cylinders``).
        axis_vector : np.ndarray
            Vectors pointing from top to bottom for every cylinder.
        L : float
            Length of the axis vector (assumed identical for all cylinders).
        unitary_vectors : np.ndarray
            Normalized axis vectors for each cylinder.
        """
        self.set_of_cylinders = set_of_cylinders
        self.mesh = mesh
        self.scene = scene
        self.R = R
        self.bottoms = self.set_of_cylinders[:,0]
        self.tops = self.set_of_cylinders[:,1]
        self.axis_vector = self.bottoms - self.tops
        self.L = np.linalg.norm(self.axis_vector[0])
        self.unitary_vectors = (1/self.L)*self.axis_vector

     
    def distance_to_axis(self, points, working_indices):
        r"""Compute perpendicular distances from points to cylinder axes.

        Given a set of 3D points and corresponding cylinder indices, this returns
        the shortest distance from each point to the axis of its associated
        cylinder.

        Parameters
        ----------
        points : np.ndarray
            Array of shape ``(n, 3)`` containing the query points.
        working_indices : np.ndarray
            Indices selecting which cylinder each point corresponds to.

        Returns
        -------
        distances : np.ndarray
            Array of shape ``(n,)`` with the orthogonal distance from each
            point to its cylinder axis.

        Notes
        -----
        Computation uses vector projection: points are projected onto the axis,
        then the norm of the orthogonal component gives the distance.
        """
        working_tops = self.tops[working_indices] # select approriate tops
        working_unitary_vectors = self.unitary_vectors[working_indices] # select appropriate unitary vectors
        # compute the points in the cylinder that are perpendicular to the input points
        parameters_in_cylinder = np.einsum('ij,ij->i', working_unitary_vectors, points - working_tops) # the parameter on the cylinder is given by <footpoint -top, unit_vector>
        points_in_cylinder  = working_tops + (parameters_in_cylinder*working_unitary_vectors.T).T # point = top + paremeter*unit_vector
        #finally, compute the distances
        distances = np.linalg.norm(points_in_cylinder - points, axis=1) # self explanatory
        return distances

     
    def compute_safe_spheres(self, list_of_points, working_indices):
        r"""
        Evaluate collision state at sampled points via safe spheres.

        Implements the SPM2024 criterion: for each query point, retrieve the
        closest footpoint on the mesh, measure signed distance relative to the
        surface normal and to the cylinder axis, and classify the point as
        colliding, non-colliding, or undetermined.

        Parameters
        ----------
        list_of_points : list or np.ndarray
            Array-like collection of 3D points to test.
        working_indices : list or np.ndarray
            Indices mapping each query point to its corresponding cylinder.

        Returns
        -------
        collision_index : np.ndarray
            Integer labels per point:
            ``-2`` undetermined, ``-1`` below the cutting plane (safe),
            ``0`` colliding, ``1`` non-colliding.
        list_of_points : np.ndarray
            Input points, converted to a NumPy array.
        footpoints : np.ndarray
            Closest points on the mesh for each query point.
        safe_distances : np.ndarray
            Signed safety margins (surface distance minus cylinder radius).

        Notes
        -----
        - Uses the raycasting scene to obtain closest points.
        - Considers footpoint position relative to the cutting plane and cylinder
          axis to determine collision state.
        """
        
        collision_index = -2*np.ones(len(list_of_points)).astype(int) # set the indicies to undetermined by default
        list_of_points = np.array(list_of_points) # convert into numpy array

        # get footpoints and the triangles they lie on
        footpoints_triangles_and_such = self.scene.compute_closest_points(
            list_of_points.astype(np.float32))
        footpoints = footpoints_triangles_and_such['points'].numpy()
        triangles = footpoints_triangles_and_such['primitive_ids'].numpy()

        # compute distance between the points and the footpoints
        distances = np.linalg.norm(footpoints - list_of_points, axis = 1)

        # checkplane side for the footpoints
        footpoints_tool_side = np.einsum('ij,ij->i', 
                                         -self.axis_vector[working_indices], 
                                         footpoints-self.bottoms[working_indices]) # checks plane side but faster!
        
        # if footpoints_tool_side is negative, then the footpoint lies below the tool cutting plane (hence non colliding)
        collision_index[footpoints_tool_side <= 1e-6] = -1 # label those as non colliding 
        # 1e-6 is used insted of 0 or the sake of numerical rounding

        # get sign of the distance from the points to the surface
        signs_point_to_surface = signs_points_to_surface(list_of_points,
                                                            footpoints, 
                                                            np.asarray(self.mesh.triangle_normals)[triangles])
        
        #! this is likely not usable in closed meshes
        # are_footpoints_on_boundary = are_points_on_boundary(footpoints) # check if a footpoint is on the boundary
        # # if the point has footpoint on the boundary and is labeled to be below tool the surface, change its value
        # signs_point_to_surface[(signs_point_to_surface < 0) & are_footpoints_on_boundary] *= -1  

        safe_distances = signs_point_to_surface*distances - self.R # get safe distance for the safe balls
        distances_to_cylinders = self.distance_to_axis(footpoints, working_indices) # get distance to the cylinders
        # distances_to_cylinders < self.R - 0.000125 aims to avoid collision detection with footpoints that lie on the cutting tool
        collision_index[np.logical_and(np.logical_or( safe_distances < 0,  distances_to_cylinders < self.R - 0.000125), collision_index != -1)  ] = 0
        # if the footpoint lies on the cutting edge, the tool is non colliding either
        # the previous computations have made sure that the footpoint does not lie inside the cylinder, nor below the cutting plane
        # hence we can check if it is in the cutting edge by measuring the distace with a threshold
        distances_to_bottoms = np.linalg.norm(footpoints - self.bottoms[working_indices], axis = 1)- self.R
        collision_index[np.logical_and(collision_index == -2, np.isclose(distances_to_bottoms, np.zeros(len(distances_to_bottoms)), atol=5e-4))] = -1

        # it could happen that you are moving further away from the bottom. Hence, the point is non colliding
        # we are gonna check this by measuring the distance to the top.
        # That is going to be measured as the distance from the point to the top plus the safe distance
        # since that is what would give the next point for computation
        distance_to_tops = np.linalg.norm(list_of_points - self.tops[working_indices], axis = 1) +  safe_distances
        distance_compared_to_top = distance_to_tops - self.L # measures the excess in case that there is some
        collision_index[np.logical_and(collision_index == -2, distance_compared_to_top > 0)] = -1

        collision_index[collision_index == -2] = 1
        return (collision_index, list_of_points, footpoints, safe_distances)


     
    def compute_safe_spheres_not_inside_check(self, list_of_points, working_indices):
        r"""
        Safe-sphere evaluation without inside-cylinder checks.

        Variant of :meth:`compute_safe_spheres` that skips the distance-to-axis
        check, useful when avoiding internal intersections is not required.

        Parameters
        ----------
        list_of_points : list or np.ndarray
            Array-like collection of 3D points to test.
        working_indices : list or np.ndarray
            Indices mapping each query point to its corresponding cylinder.

        Returns
        -------
        collision_index : np.ndarray
            Integer labels per point:
            ``-2`` undetermined, ``-1`` below the cutting plane (safe),
            ``0`` colliding, ``1`` non-colliding.
        list_of_points : np.ndarray
            Input points, converted to a NumPy array.
        footpoints : np.ndarray
            Closest points on the mesh for each query point.
        safe_distances : np.ndarray
            Signed safety margins (surface distance minus cylinder radius).

        Notes
        -----
        Still uses the raycasting scene for closest-point queries and the
        surface normal for signed distances, but omits the axial distance
        comparison.
        """
        
        collision_index = -2*np.ones(len(list_of_points)).astype(int) # set the indicies to undetermined by default
        list_of_points = np.array(list_of_points) # convert into numpy array

        # get footpoints and the triangles they lie on
        footpoints_triangles_and_such = self.scene.compute_closest_points(
            list_of_points.astype(np.float32))
        footpoints = footpoints_triangles_and_such['points'].numpy()
        triangles = footpoints_triangles_and_such['primitive_ids'].numpy()

        # compute distance between the points and the footpoints
        distances = np.linalg.norm(footpoints - list_of_points, axis = 1)

        # checkplane side for the footpoints
        footpoints_tool_side = np.einsum('ij,ij->i', 
                                         -self.axis_vector[working_indices], 
                                         footpoints-self.bottoms[working_indices]) # checks plane side but faster!
        
        # if footpoints_tool_side is negative, then the footpoint lies below the tool cutting plane (hence non colliding)
        collision_index[footpoints_tool_side <= 1e-6] = -1 # label those as non colliding 
        # 1e-6 is used insted of 0 or the sake of numerical rounding

        # get sign of the distance from the points to the surface
        signs_point_to_surface = signs_points_to_surface(list_of_points,
                                                            footpoints, 
                                                            np.asarray(self.mesh.triangle_normals)[triangles])
        
        #! this is likely not usable in closed meshes
        # are_footpoints_on_boundary = are_points_on_boundary(footpoints) # check if a footpoint is on the boundary
        # # if the point has footpoint on the boundary and is labeled to be below tool the surface, change its value
        # signs_point_to_surface[(signs_point_to_surface < 0) & are_footpoints_on_boundary] *= -1  

        safe_distances = signs_point_to_surface*distances - self.R # get safe distance for the safe balls
        # distances_to_cylinders = self.distance_to_axis(footpoints, working_indices) # get distance to the cylinders
        # # distances_to_cylinders < self.R - 0.000125 aims to avoid collision detection with footpoints that lie on the cutting tool
        # collision_index[np.logical_and(np.logical_or( safe_distances < 0,  distances_to_cylinders < self.R - 0.000125), collision_index != -1)  ] = 0
        # if the footpoint lies on the cutting edge, the tool is non colliding either
        # the previous computations have made sure that the footpoint does not lie inside the cylinder, nor below the cutting plane
        # hence we can check if it is in the cutting edge by measuring the distace with a threshold
        distances_to_bottoms = np.linalg.norm(footpoints - self.bottoms[working_indices], axis = 1)- self.R
        collision_index[np.logical_and(collision_index == -2, np.isclose(distances_to_bottoms, np.zeros(len(distances_to_bottoms)), atol=5e-4))] = -1

        # it could happen that you are moving further away from the bottom. Hence, the point is non colliding
        # we are gonna check this by measuring the distance to the top.
        # That is going to be measured as the distance from the point to the top plus the safe distance
        # since that is what would give the next point for computation
        distance_to_tops = np.linalg.norm(list_of_points - self.tops[working_indices], axis = 1) +  safe_distances
        distance_compared_to_top = distance_to_tops - self.L # measures the excess in case that there is some
        collision_index[np.logical_and(collision_index == -2, distance_compared_to_top > 0)] = -1

        collision_index[collision_index == -2] = 1
        return (collision_index, list_of_points, footpoints, safe_distances)
            

     
    def get_next_points(self, information_matrix, working_indices):
        r"""
        Advance sampling along cylinder axes using the last safe distances.

        Parameters
        ----------
        information_matrix : np.ndarray
            Table storing per-cylinder histories (points, footpoints, safe
            distances, collision labels, iterations).
        working_indices : np.ndarray
            Indices of cylinders to advance.

        Returns
        -------
        np.ndarray
            Next set of points to evaluate, obtained by stepping from the last
            sampled point along the cylinder direction by the last safe distance.
        """
        # from the lists of points in the cylinder, get only the last one for each considered cylinder
        list_of_points = np.array(information_matrix[working_indices, index_of_list_of_points_in_cylinder].tolist())[:, -1]
        list_of_vectors = self.unitary_vectors[working_indices]
        list_of_safe_distances = np.array(information_matrix[working_indices, index_of_list_of_safe_distances].tolist())[:, -1]
        return list_of_points + list_of_safe_distances[:, np.newaxis]*list_of_vectors
        
    #! BASE
    def collision_detection_no_gaps_not_inside(self):
        r"""
        Iteratively classify cylinder collisions without inside-axis checks.

        Starts with all cylinders labeled unknown ('?') and advances along each
        cylinder using safe-sphere evaluations until every cylinder is classified or a
        collision is found.

        Returns
        -------
        tuple
            ``(iterations, information_matrix)`` where ``iterations`` is the
            number of refinement steps performed and ``information_matrix`` is
            the per-cylinder table of points, footpoints, safe distances, labels,
            and iteration history.

        Information Matrix Structure
        ----------------------------
        Each row stores:
            0. Collision State ('?', True, False)
            1. cylinder Index
            2. cylinder Bottom (3D)
            3. cylinder Top (3D)
            4. List of Points sampled along the cylinder
            5. List of Footpoints on the mesh
            6. List of Safe Distances
            7. Collision Indices per sampled point
            8. List of Iterations when each sample was taken

        Process
        -------
        1. Initialize the information matrix.
        2. Evaluate tops with :meth:`compute_safe_spheres_not_inside_check`.
        3. Advance points along each undecided cylinder using
           :meth:`get_next_points` and re-evaluate until all are classified or
           an early collision is detected.

        Notes
        -----
        The variant omits checks that prevent points from lying inside the
        cylinder itself (hence the "not inside" name).
        """

        # initialization of the information_matrix
        information_matrix = np.array([ ['?',i ,self.bottoms[i],self.tops[i],  [],[],[],[],[]] for i in range(len(self.tops))], dtype = object) 

        iteracion = 0
        iteration = list(iteracion*np.ones(len(self.tops)).astype(int))
        # indices to work with
        working_indices = information_matrix[information_matrix[:, index_of_is_cylinder_colliding] == '?'][:, index_of_cylinder_index].astype(int) 
        
        list_of_collision_index, list_of_points, list_of_footpoints, list_of_safe_distances= self.compute_safe_spheres_not_inside_check(self.tops, working_indices)
        
        # place the information in an iterable so that we can easilly change the info in the information matrix
        attributes = [list_of_points, list_of_footpoints, list_of_safe_distances, list_of_collision_index.astype(int), iteration]
        # modify the information
        for index_of_attribute, attribute in zip(range(index_of_list_of_points_in_cylinder, index_of_list_of_iterations + 1), attributes):
            # we iterate over the attributes we want to modify
            # what we do is: in the specified indices, the attribute is changed to the refreshed list with the extra information added
            information_matrix[working_indices, index_of_attribute] = [previous_list + [actual_value] for previous_list, actual_value in zip(information_matrix[:, index_of_attribute] , attribute)]
        # set cylinders to colliding or noncolliding depending on the value of the first top
        for i, val in zip([0, -1], [True, False]):
            information_matrix[np.where(list_of_collision_index.astype(int) == i)[0].astype(int), index_of_is_cylinder_colliding] = val
        
        while (np.any(information_matrix[:,index_of_is_cylinder_colliding] == '?') and np.all(information_matrix[:,index_of_is_cylinder_colliding] != True)) and iteracion < 100:
            # hte loop iterates while there are cylinders whose collidingness has not been decided yet and there are no colliding cylinders found
            iteracion += 1
            
            # indices to work with
            #   they are selected to be those as not labeled as False yet. They need to be int.
            working_indices      = information_matrix[information_matrix[:, index_of_is_cylinder_colliding] == '?'][:, index_of_cylinder_index].astype(int) 
            # list_of_points_prev = self.get_next_points(information_matrix=information_matrix, working_indices=working_indices)
            list_of_points_prev = self.get_next_points(information_matrix=information_matrix, working_indices=working_indices)
            list_of_collision_index, list_of_points, list_of_footpoints, list_of_safe_distances = self.compute_safe_spheres_not_inside_check(list_of_points_prev, working_indices)

            # first of all, set the ones with -1 to False
            list_of_collision_index = list_of_collision_index.astype(int)
            if list_of_collision_index[list_of_collision_index == -1].tolist():
                information_matrix[np.array(working_indices)[list_of_collision_index == -1].astype(int), index_of_is_cylinder_colliding] = False
            
            if list_of_collision_index[list_of_collision_index == 0].tolist():
                information_matrix[working_indices[list_of_collision_index == 0], index_of_is_cylinder_colliding] = True
            
            # add now the information to every index
            iteration = list(iteracion*np.ones(len(list_of_points)).astype(int))
            attributes = [list_of_points, list_of_footpoints, list_of_safe_distances, list_of_collision_index.astype(int), iteration]
            # modify the information
            for index_of_attribute, attribute in zip(range(index_of_list_of_points_in_cylinder, index_of_list_of_iterations + 1), attributes):
                # we iterate over the attributes we want to modify
                # what we do is: in the specified indices, the attribute is changed to the refreshed list with the extra information added
                information_matrix[working_indices, index_of_attribute] = [previous_list + [actual_value] for previous_list, actual_value in zip(information_matrix[working_indices, index_of_attribute] , attribute)]
            
        return (iteracion, information_matrix)
    
    #! BASE
    def collision_detection_no_gaps(self):
        r"""
        Iteratively classify cylinder collisions with full inside-axis checks.

        Starts all cylinders as unknown ('?') and repeatedly evaluates points along
        each cylinder via :meth:`compute_safe_spheres` until every cylinder is
        classified or a collision is detected.

        Returns
        -------
        tuple
            ``(iterations, information_matrix)`` where ``iterations`` is the
            number of refinement steps performed and ``information_matrix`` is
            the per-cylinder table of points, footpoints, safe distances, labels,
            and iteration history.

        Information Matrix Structure
        ----------------------------
        Each row stores:
            0. Collision State ('?', True, False)
            1. cylinder Index
            2. cylinder Bottom (3D)
            3. cylinder Top (3D)
            4. List of Points sampled along the cylinder
            5. List of Footpoints on the mesh
            6. List of Safe Distances
            7. Collision Indices per sampled point
            8. List of Iterations when each sample was taken

        Process
        -------
        1. Initialize the information matrix.
        2. Evaluate tops with :meth:`compute_safe_spheres`.
        3. Advance points along each undecided cylinder using
           :meth:`get_next_points` and re-evaluate until all are classified or
           an early collision is detected.
        """

        # initialization of the information_matrix
        information_matrix = np.array([ ['?',i ,self.bottoms[i],self.tops[i],  [],[],[],[],[]] for i in range(len(self.tops))], dtype = object) 

        iteracion = 0
        iteration = list(iteracion*np.ones(len(self.tops)).astype(int))
        # indices to work with
        working_indices = information_matrix[information_matrix[:, index_of_is_cylinder_colliding] == '?'][:, index_of_cylinder_index].astype(int) 
        
        list_of_collision_index, list_of_points, list_of_footpoints, list_of_safe_distances= self.compute_safe_spheres(self.tops, working_indices)
        
        # place the information in an iterable so that we can easilly change the info in the information matrix
        attributes = [list_of_points, list_of_footpoints, list_of_safe_distances, list_of_collision_index.astype(int), iteration]
        # modify the information
        for index_of_attribute, attribute in zip(range(index_of_list_of_points_in_cylinder, index_of_list_of_iterations + 1), attributes):
            # we iterate over the attributes we want to modify
            # what we do is: in the specified indices, the attribute is changed to the refreshed list with the extra information added
            information_matrix[working_indices, index_of_attribute] = [previous_list + [actual_value] for previous_list, actual_value in zip(information_matrix[:, index_of_attribute] , attribute)]
        # set cylinders to colliding or noncolliding depending on the value of the first top
        for i, val in zip([0, -1], [True, False]):
            information_matrix[np.where(list_of_collision_index.astype(int) == i)[0].astype(int), index_of_is_cylinder_colliding] = val
        
        while (np.any(information_matrix[:,index_of_is_cylinder_colliding] == '?') and np.all(information_matrix[:,index_of_is_cylinder_colliding] != True) )and iteracion < 100:
            # hte loop iterates while there are cylinders whose collidingness has not been decided yet and there are no colliding cylinders found
            iteracion += 1
            
            # indices to work with
            #   they are selected to be those as not labeled as False yet. They need to be int.
            working_indices      = information_matrix[information_matrix[:, index_of_is_cylinder_colliding] == '?'][:, index_of_cylinder_index].astype(int) 
            # list_of_points_prev = self.get_next_points(information_matrix=information_matrix, working_indices=working_indices)
            list_of_points_prev = self.get_next_points(information_matrix=information_matrix, working_indices=working_indices)
            list_of_collision_index, list_of_points, list_of_footpoints, list_of_safe_distances = self.compute_safe_spheres(list_of_points_prev, working_indices)

            # first of all, set the ones with -1 to False
            list_of_collision_index = list_of_collision_index.astype(int)
            if list_of_collision_index[list_of_collision_index == -1].tolist():
                information_matrix[np.array(working_indices)[list_of_collision_index == -1].astype(int), index_of_is_cylinder_colliding] = False
            
            if list_of_collision_index[list_of_collision_index == 0].tolist():
                information_matrix[working_indices[list_of_collision_index == 0], index_of_is_cylinder_colliding] = True
            
            # add now the information to every index
            iteration = list(iteracion*np.ones(len(list_of_points)).astype(int))
            attributes = [list_of_points, list_of_footpoints, list_of_safe_distances, list_of_collision_index.astype(int), iteration]
            # modify the information
            for index_of_attribute, attribute in zip(range(index_of_list_of_points_in_cylinder, index_of_list_of_iterations + 1), attributes):
                # we iterate over the attributes we want to modify
                # what we do is: in the specified indices, the attribute is changed to the refreshed list with the extra information added
                information_matrix[working_indices, index_of_attribute] = [previous_list + [actual_value] for previous_list, actual_value in zip(information_matrix[working_indices, index_of_attribute] , attribute)]
            
        return (iteracion, information_matrix)
    
    # ## NOT USED
    # def collision_detection_no_gaps_all_cylinders(self):
    #     """
    #     Conducts an exhaustive collision detection process without any gaps, iteratively assessing each cylinder's 
    #     collision state until all cylinders are evaluated or a colliding cylinder is found.

    #     This method initiates with the assumption that the collision state of each cylinder is unknown ('?').
    #     Collision detection is based on the our definitions and propositions. The method updates cylinder states
    #     iteratively.

    #     Returns:
    #     -------
    #     tuple
    #         A tuple containing:
    #         - int: The number of iterations it took to resolve the collision states of all cylinders.
    #         - np.ndarray: The updated information matrix detailing the current state of each cylinder, including whether 
    #                     it is colliding, non-colliding, or undetermined.

    #     Information Matrix Structure:
    #     -----------------------------
    #     The information matrix contains several columns that store different types of data for each cylinder:
    #         0. Collision State ('?', True, False) - Initial unknown state '?', True for colliding, False for non-colliding.
    #         1. cylinder Index - Numeric index of the cylinder in the set.
    #         2. cylinder Bottom - 3D coordinates of the bottom point of the cylinder.
    #         3. cylinder Top - 3D coordinates of the top point of the cylinder.
    #         4. List of Points - Dynamic list of points checked for collision along the cylinder.
    #         5. List of Footpoints - Corresponding closest points on the mesh for each point checked.
    #         6. List of Safe Distances - Computed safe distances for each point to determine if it is within a safe buffer.
    #         7. Collision Indices - Dynamic list of collision results for each point checked.
    #         8. List of Iterations - Records the iteration number when each point was checked.

    #     Process:
    #     --------
    #     1. Initializes the information matrix with default values for all cylinders.
    #     2. Iteratively computes the safe distances and checks for collisions using `compute_safe_spheres`.
    #     3. Updates the information matrix with new data after each iteration, adjusting points based on their last known safe positions.
    #     4. Continues until all cylinders are confirmed as non colliding or a collision is found.

    #     Notes:
    #     -----
    #     - The method dynamically adjusts the points of evaluation along the cylinder based on previously 
    #       calculated safe distances.
    #     - It terminates when all cylinders are confirmed as non colliding or a collision is found.
    #     - In the final result, only case where a cylinder's colliding state can be '?' is if there's a collision
    #       in another cylinder and it has been detected.
    #     """

    #     # initialization of the information_matrix
    #     information_matrix = np.array([ ['?',i ,self.bottoms[i],self.tops[i],  [],[],[],[],[]] for i in range(len(self.tops))], dtype = object) 

    #     iteracion = 0
    #     iteration = list(iteracion*np.ones(len(self.tops)).astype(int))
    #     # indices to work with
    #     working_indices = information_matrix[information_matrix[:, index_of_is_cylinder_colliding] == '?'][:, index_of_cylinder_index].astype(int) 
        
    #     list_of_collision_index, list_of_points, list_of_footpoints, list_of_safe_distances= self.compute_safe_spheres(self.tops, working_indices)
        
    #     # place the information in an iterable so that we can easilly change the info in the information matrix
    #     attributes = [list_of_points, list_of_footpoints, list_of_safe_distances, list_of_collision_index.astype(int), iteration]
    #     # modify the information
    #     for index_of_attribute, attribute in zip(range(index_of_list_of_points_in_cylinder, index_of_list_of_iterations + 1), attributes):
    #         # we iterate over the attributes we want to modify
    #         # what we do is: in the specified indices, the attribute is changed to the refreshed list with the extra information added
    #         information_matrix[working_indices, index_of_attribute] = [previous_list + [actual_value] for previous_list, actual_value in zip(information_matrix[:, index_of_attribute] , attribute)]
    #     # set cylinders to colliding or noncolliding depending on the value of the first top
    #     for i, val in zip([0, -1], [True, False]):
    #         information_matrix[np.where(list_of_collision_index.astype(int) == i)[0].astype(int), index_of_is_cylinder_colliding] = val
        
    #     while np.any(information_matrix[:,index_of_is_cylinder_colliding] == '?') and iteracion < 100:
    #         # hte loop iterates while there are cylinders whose collidingness has not been decided yet and there are no colliding cylinders found
    #         iteracion += 1
            
    #         # indices to work with
    #         #   they are selected to be those as not labeled as False yet. They need to be int.
    #         working_indices      = information_matrix[information_matrix[:, index_of_is_cylinder_colliding] == '?'][:, index_of_cylinder_index].astype(int) 
    #         # list_of_points_prev = self.get_next_points(information_matrix=information_matrix, working_indices=working_indices)
    #         list_of_points_prev = self.get_next_points(information_matrix=information_matrix, working_indices=working_indices)
    #         list_of_collision_index, list_of_points, list_of_footpoints, list_of_safe_distances = self.compute_safe_spheres(list_of_points_prev, working_indices)

    #         # first of all, set the ones with -1 to False
    #         list_of_collision_index = list_of_collision_index.astype(int)
    #         if list_of_collision_index[list_of_collision_index == -1].tolist():
    #             information_matrix[np.array(working_indices)[list_of_collision_index == -1].astype(int), index_of_is_cylinder_colliding] = False
            
    #         if list_of_collision_index[list_of_collision_index == 0].tolist():
    #             information_matrix[working_indices[list_of_collision_index == 0], index_of_is_cylinder_colliding] = True
            
    #         # add now the information to every index
    #         iteration = list(iteracion*np.ones(len(list_of_points)).astype(int))
    #         attributes = [list_of_points, list_of_footpoints, list_of_safe_distances, list_of_collision_index.astype(int), iteration]
    #         # modify the information
    #         for index_of_attribute, attribute in zip(range(index_of_list_of_points_in_cylinder, index_of_list_of_iterations + 1), attributes):
    #             # we iterate over the attributes we want to modify
    #             # what we do is: in the specified indices, the attribute is changed to the refreshed list with the extra information added
    #             information_matrix[working_indices, index_of_attribute] = [previous_list + [actual_value] for previous_list, actual_value in zip(information_matrix[working_indices, index_of_attribute] , attribute)]
            
    #     return (iteracion, information_matrix)
