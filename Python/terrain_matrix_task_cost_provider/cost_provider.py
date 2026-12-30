"""Euclidean initial distances and greedy feasible path feedback for task allocation.

Indices are Python node indices: 0 is the base and 1..N are task IDs.
Node coordinates are (N+1, 3); paths are (K, 3), all in metres.
"""

import copy
import heapq

import numpy as np

from terrain import sample_height


def _positions(value, name, allow_empty=False):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or array.shape[1] != 3 or (not allow_empty and len(array) == 0) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite array of shape (N, 3)")
    return array.copy()


def _path_length(path):
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def coarse_graph(terrain_map, settings, stride):
    """Return adjacency, flight surface and centre coordinates, rows then cols."""
    elevation = np.asarray(terrain_map["elevation"], dtype=float)
    ny, nx = elevation.shape
    rows, cols = (ny + stride - 1) // stride, (nx + stride - 1) // stride
    heights = np.empty((rows, cols))
    for row in range(rows):
        for col in range(cols):
            heights[row, col] = elevation[row * stride:min((row + 1) * stride, ny), col * stride:min((col + 1) * stride, nx)].max()
    surface = heights + settings["desired_clearance"]
    centers_x = np.array([(terrain_map["x_edges"][col * stride] + terrain_map["x_edges"][min((col + 1) * stride, nx)]) / 2 for col in range(cols)])
    centers_y = np.array([(terrain_map["y_edges"][row * stride] + terrain_map["y_edges"][min((row + 1) * stride, ny)]) / 2 for row in range(rows)])
    adjacency = [[] for _ in range(rows * cols)]
    for row in range(rows):
        for col in range(cols):
            for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
                rr, cc = row + dr, col + dc
                if not (0 <= rr < rows and 0 <= cc < cols):
                    continue
                # Baseline construction keeps all eight neighbors.
                # Actual terrain constraints are checked on the baseline path.
                weight = float(np.linalg.norm([centers_x[cc] - centers_x[col], centers_y[rr] - centers_y[row], surface[rr, cc] - surface[row, col]]))
                left, right = row * cols + col, rr * cols + cc
                adjacency[left].append((right, weight))
                adjacency[right].append((left, weight))
    return adjacency, surface, centers_x, centers_y


def _dijkstra(adjacency, start, targets):
    distances = np.full(len(adjacency), np.inf)
    previous = np.full(len(adjacency), -1, dtype=np.int64)
    distances[start] = 0.0
    queue = [(0.0, start)]
    remaining = set(targets)
    while queue and remaining:
        distance, node = heapq.heappop(queue)
        if distance > distances[node]:
            continue
        remaining.discard(node)
        for neighbor, weight in adjacency[node]:
            candidate = distance + weight
            if candidate < distances[neighbor] - 1e-12:
                distances[neighbor], previous[neighbor] = candidate, node
                heapq.heappush(queue, (candidate, neighbor))
    return distances, previous


def _reconstruct(start, goal, previous):
    result = [goal]
    while result[-1] != start:
        parent = int(previous[result[-1]])
        if parent < 0:
            return []
        result.append(parent)
        if len(result) > len(previous):
            raise RuntimeError("Dijkstra predecessor cycle")
    return result[::-1]


def _coarse_cell(position, centers_x, centers_y):
    # argmin takes the first centre on an exact tie, like the document source.
    row = int(np.argmin(np.abs(centers_y - position[1])))
    col = int(np.argmin(np.abs(centers_x - position[0])))
    return row * len(centers_x) + col


def coarse_path(start_position, end_position, indices, surface, centers_x, centers_y, terrain_map, settings):
    """Preserve endpoints and explicit vertical terminal access, no corner cuts."""
    if not indices:
        return np.empty((0, 3))
    rows, cols = np.divmod(indices, surface.shape[1])
    positions = np.column_stack([centers_x[cols], centers_y[rows], surface[rows, cols]])
    local_height, inside = sample_height(terrain_map, np.vstack([start_position[:2], end_position[:2]]))
    if not inside.all():
        return np.empty((0, 3))
    start_anchor = max(start_position[2], local_height[0] + settings["desired_clearance"])
    start_raised = max(start_anchor, positions[0, 2])
    path = [start_position, np.r_[start_position[:2], start_anchor], np.r_[start_position[:2], start_raised], np.r_[positions[0, :2], start_raised], positions[0]]
    for index in range(len(positions) - 1):
        transit = surface[min(rows[index:index + 2]):max(rows[index:index + 2]) + 1, min(cols[index:index + 2]):max(cols[index:index + 2]) + 1].max()
        path.extend([np.r_[positions[index, :2], transit], np.r_[positions[index + 1, :2], transit], positions[index + 1]])
    end_anchor = max(end_position[2], local_height[1] + settings["desired_clearance"])
    end_raised = max(end_anchor, positions[-1, 2])
    path.extend([np.r_[positions[-1, :2], end_raised], np.r_[end_position[:2], end_raised], np.r_[end_position[:2], end_anchor], end_position])
    path = np.asarray(path, dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-10]
    # Keeping the remaining collinear anchors is intentional: their explicit
    # local-clearance boundary makes task-terminal exemptions unambiguous.
    return path[keep]


def _safe_coarse_adjacency(terrain_map,settings,stride,adjacency,surface,centers_x,centers_y):
    """Prune unsafe transitions for baseline repair; initial costs stay Euclidean.

    Upper-clearance bounds use the lowest inflated fine cell in each crossed
    coarse rectangle, so raised transit segments cannot overfly low ground at
    excessive clearance. Endpoint queries additionally reject invalid centres.
    Complete reconstructed paths still require the original path_metrics check.
    """
    elevation=terrain_map['elevation']
    lower=np.empty_like(surface)
    for row in range(len(centers_y)):
        for col in range(len(centers_x)):
            lower[row,col]=np.min(elevation[row*stride:min((row+1)*stride,len(elevation)),
                                           col*stride:min((col+1)*stride,elevation.shape[1])])
    yy,xx=np.meshgrid(centers_y,centers_x,indexing='ij')
    centres=np.column_stack((xx.ravel(),yy.ravel(),surface.ravel()))
    heights,inside=sample_height(terrain_map,centres[:,:2])
    clearance=centres[:,2]-heights
    valid=(inside & np.isfinite(clearance) & (clearance>=settings['minimum_clearance']-1e-9) &
           (clearance<=settings['maximum_clearance']+1e-9))
    safe=[[] for _ in adjacency]
    for i,neighbors in enumerate(adjacency):
        if not valid[i]:continue
        row,col=divmod(i,surface.shape[1])
        for j,_ in neighbors:
            if not valid[j]:continue
            rr,cc=divmod(j,surface.shape[1])
            bounds=(slice(min(row,rr),max(row,rr)+1),slice(min(col,cc),max(col,cc)+1))
            transit=float(np.max(surface[bounds]))
            if transit-float(np.min(lower[bounds]))>settings['maximum_clearance']+1e-9:continue
            weight=2*transit-centres[i,2]-centres[j,2]+np.linalg.norm(centres[i,:2]-centres[j,:2])
            safe[i].append((j,float(weight)))
    return safe,centres


class CostProvider:
    """Symmetric lengths: straight-line initially, then best feasible feedback.

    Matrix settings: integer grid_stride >= 1.
    First feasible feedback replaces the initial estimate, even if longer.
    ``edge_path`` and ``snapshot`` return copies; callers cannot mutate cache.
    """

    def __init__(self, node_positions, terrain_map, settings, matrix_settings, task_positions=None):
        from objective import path_metrics

        self.node_positions = _positions(node_positions, "node_positions")
        self.terrain_map = terrain_map
        self.objective_settings = copy.deepcopy(settings)
        self.task_positions = _positions(self.node_positions[1:] if task_positions is None else task_positions, "task_positions", allow_empty=True)
        stride = matrix_settings["grid_stride"]
        if isinstance(stride, (bool, np.bool_)) or not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("grid_stride must be a positive integer")
        for name in ("minimum_clearance", "desired_clearance", "maximum_clearance"):
            value = settings[name]
            if not np.isscalar(value) or not np.isreal(value) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not settings["minimum_clearance"] <= settings["desired_clearance"] <= settings["maximum_clearance"]:
            raise ValueError("clearance must satisfy minimum <= desired <= maximum")
        n = len(self.node_positions)
        self.distance_matrix = np.zeros((n, n))
        self.feasible_matrix = np.eye(n, dtype=bool)
        self.observation_count = np.zeros((n, n), dtype=np.int64)
        self.success_count = np.zeros((n, n), dtype=np.int64)
        self.failure_count = np.zeros((n, n), dtype=np.int64)
        self.best_feasible_length = np.full((n, n), np.inf)
        np.fill_diagonal(self.best_feasible_length, 0.0)
        self.best_paths = [[None for _ in range(n)] for _ in range(n)]
        self.last_attempt_paths = [[None for _ in range(n)] for _ in range(n)]
        self.last_attempt_feasible = np.zeros((n, n), dtype=bool)
        self.maximum_round_change = 0.0
        adjacency, surface, centers_x, centers_y = coarse_graph(terrain_map, settings, int(stride))
        cells = [_coarse_cell(point, centers_x, centers_y) for point in self.node_positions]
        for i in range(n):
            self.best_paths[i][i] = self.node_positions[[i]].copy()
            _, previous = _dijkstra(adjacency, cells[i], cells[i + 1:])
            for j in range(i + 1, n):
                indices = _reconstruct(cells[i], cells[j], previous)
                path = coarse_path(self.node_positions[i], self.node_positions[j], indices, surface, centers_x, centers_y, terrain_map, settings)
                if len(path) == 0:
                    path = self.node_positions[[i, j]].copy()
                    feasible = False
                else:
                    feasible = bool(path_metrics(path, terrain_map, settings, task_positions=self.task_positions)["feasible"])
                distance = float(np.linalg.norm(self.node_positions[i] - self.node_positions[j]))
                self.distance_matrix[i, j] = self.distance_matrix[j, i] = distance
                self.feasible_matrix[i, j] = self.feasible_matrix[j, i] = feasible
                self.best_paths[i][j], self.best_paths[j][i] = path.copy(), path[::-1].copy()
        self.initial_distance_matrix = self.distance_matrix.copy()
        self._repair_initial_paths(adjacency,surface,centers_x,centers_y,int(stride))

    def _repair_initial_paths(self,adjacency=None,surface=None,centers_x=None,centers_y=None,stride=None):
        """Repair failed coarse baselines without changing document D0/history.

        Try a checked direct connection, then a pruned safe terrain corridor.
        Remaining failures may use a
        shortest concatenation of already safe baseline edges. The graph is
        frozen before repair: no failed edge or recursively repaired detour is
        treated as a proven connection. Validate the complete path in BOTH
        directions before committing a symmetric feasible flag and path pair.
        Passing another task coordinate is transit, not reassignment/service.
        A missing or unsafe alternative leaves the original failure intact.
        """
        from objective import path_metrics

        def safe_both_directions(path):
            return (path_metrics(path,self.terrain_map,self.objective_settings,
                                 task_positions=self.task_positions)['feasible'] and
                    path_metrics(path[::-1],self.terrain_map,self.objective_settings,
                                 task_positions=self.task_positions)['feasible'])

        n=len(self.node_positions)
        failed=[(i,j) for i in range(n) for j in range(i+1,n) if not self.feasible_matrix[i,j]]
        if not failed:
            return
        remaining=[]
        for i,j in failed:
            direct=self.node_positions[[i,j]].copy()
            if safe_both_directions(direct):
                self.best_paths[i][j],self.best_paths[j][i]=direct,direct[::-1].copy()
                self.feasible_matrix[i,j]=self.feasible_matrix[j,i]=True
            else:
                remaining.append((i,j))
        if not remaining:
            return
        # Search alternative terrain corridors before resorting to long
        # detours through other task nodes. Only the two requested endpoints
        # are attached to each search, preserving task/service semantics.
        if adjacency is not None:
            safe_graph,centres=_safe_coarse_adjacency(self.terrain_map,self.objective_settings,
                stride,adjacency,surface,centers_x,centers_y)
            endpoint_links=[]
            for node in self.node_positions:
                closest=_coarse_cell(node,centers_x,centers_y)
                row,col=divmod(closest,surface.shape[1]);links=[]
                for rr in range(max(0,row-1),min(surface.shape[0],row+2)):
                    for cc in range(max(0,col-1),min(surface.shape[1],col+2)):
                        cell=rr*surface.shape[1]+cc
                        connection=coarse_path(node,centres[cell],[cell],surface,centers_x,
                                               centers_y,self.terrain_map,self.objective_settings)
                        if len(connection) and safe_both_directions(connection):
                            links.append((cell,_path_length(connection)))
                endpoint_links.append(links)
            still_failed=[];count=len(safe_graph)
            for i,j in remaining:
                graph=[neighbors.copy() for neighbors in safe_graph]+[[],[]]
                for virtual,node in [(count,i),(count+1,j)]:
                    for cell,weight in endpoint_links[node]:
                        graph[virtual].append((cell,weight));graph[cell].append((virtual,weight))
                distances,previous=_dijkstra(graph,count,[count+1])
                if np.isfinite(distances[count+1]):
                    indices=_reconstruct(count,count+1,previous)[1:-1]
                    candidate=coarse_path(self.node_positions[i],self.node_positions[j],indices,
                        surface,centers_x,centers_y,self.terrain_map,self.objective_settings)
                    if len(candidate) and safe_both_directions(candidate):
                        self.best_paths[i][j],self.best_paths[j][i]=candidate,candidate[::-1].copy()
                        self.feasible_matrix[i,j]=self.feasible_matrix[j,i]=True
                        continue
                still_failed.append((i,j))
            remaining=still_failed
            if not remaining:return
        adjacency=[[] for _ in range(n)]
        for i in range(n):
            for j in range(i+1,n):
                if self.feasible_matrix[i,j]:
                    path=self.best_paths[i][j]
                    if not safe_both_directions(path):
                        continue
                    weight=_path_length(path)
                    adjacency[i].append((j,weight))
                    adjacency[j].append((i,weight))
        for i in sorted({i for i,_ in remaining}):
            targets=[j for start,j in remaining if start==i]
            distances,previous=_dijkstra(adjacency,i,targets)
            for j in targets:
                if not np.isfinite(distances[j]):
                    continue
                indices=_reconstruct(i,j,previous)
                pieces=[self.best_paths[a][b] for a,b in zip(indices[:-1],indices[1:])]
                candidate=np.vstack([piece if k==0 else piece[1:] for k,piece in enumerate(pieces)])
                if safe_both_directions(candidate):
                    self.best_paths[i][j],self.best_paths[j][i]=candidate,candidate[::-1].copy()
                    self.feasible_matrix[i,j]=self.feasible_matrix[j,i]=True

    def _indices(self, i, j):
        for index in (i, j):
            if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.node_positions):
                raise ValueError("node index must be an integer in 0..N (0 is base)")
        return int(i), int(j)

    def length(self, i, j):
        i, j = self._indices(i, j)
        return float(self.distance_matrix[i, j])

    def edge_feasible(self, i, j):
        i, j = self._indices(i, j)
        return bool(self.feasible_matrix[i, j])

    def edge_path(self, i, j):
        i, j = self._indices(i, j)
        return self.best_paths[i][j].copy()

    def begin_round(self):
        self.maximum_round_change = 0.0

    def observe_leg(self, i, j, path, feasible):
        """Reject malformed observations before modifying any state.

        Failure records attempts and feasibility only; distance and best path
        remain unchanged. A later failure cannot erase a successful history.
        """
        from objective import path_metrics

        i, j = self._indices(i, j)
        path = _positions(path, "observed path")
        if len(path) < 2:
            raise ValueError("observed path must contain at least two points")
        if np.linalg.norm(path[0] - self.node_positions[i]) > 1e-7 or np.linalg.norm(path[-1] - self.node_positions[j]) > 1e-7:
            raise ValueError("observed endpoints must match node positions")
        if not isinstance(feasible, (bool, np.bool_)):
            raise ValueError("feasible must be a boolean scalar")
        if feasible and not path_metrics(path, self.terrain_map, self.objective_settings, task_positions=self.task_positions)["feasible"]:
            raise ValueError("claimed feasible path violates terrain constraints")
        if i == j:
            return
        observed_length = max(_path_length(path), float(np.linalg.norm(self.node_positions[i] - self.node_positions[j])))
        if not np.isfinite(observed_length):
            raise ValueError("observed length must be finite")
        # Every validation, including objective validation, is complete above.
        self.observation_count[i, j] += 1
        self.observation_count[j, i] = self.observation_count[i, j]
        self.last_attempt_paths[i][j], self.last_attempt_paths[j][i] = path.copy(), path[::-1].copy()
        self.last_attempt_feasible[i, j] = self.last_attempt_feasible[j, i] = bool(feasible)
        if feasible:
            self.success_count[i, j] += 1
            self.success_count[j, i] = self.success_count[i, j]
            if observed_length < self.best_feasible_length[i, j]:
                self.best_feasible_length[i, j] = self.best_feasible_length[j, i] = observed_length
                self.best_paths[i][j], self.best_paths[j][i] = path.copy(), path[::-1].copy()
                before = self.distance_matrix[i, j]
                self.distance_matrix[i, j] = self.distance_matrix[j, i] = observed_length
                self.maximum_round_change = max(self.maximum_round_change, abs(observed_length - before) / max(before, 1e-12))
            self.feasible_matrix[i, j] = self.feasible_matrix[j, i] = True
        else:
            self.failure_count[i, j] += 1
            self.failure_count[j, i] = self.failure_count[i, j]
            self.feasible_matrix[i, j] = self.feasible_matrix[j, i] = self.success_count[i, j] > 0

    def snapshot(self):
        """Independent nested copies of the complete public feedback state."""
        names = ("node_positions", "distance_matrix", "initial_distance_matrix", "feasible_matrix", "observation_count", "success_count", "failure_count", "best_feasible_length", "best_paths", "last_attempt_paths", "last_attempt_feasible", "maximum_round_change")
        return {name: copy.deepcopy(getattr(self, name)) for name in names}
