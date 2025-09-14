import math
from typing import List, Dict, Any, Tuple
import numpy as np

def _lazy_import_ortools():
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    return pywrapcp, routing_enums_pb2

def _lazy_import_sklearn():
    from sklearn.cluster import KMeans
    return KMeans

def latlng_to_local_xy_m(points_latlng: np.ndarray) -> np.ndarray:
    if len(points_latlng) == 0: 
        return points_latlng
    mean_lat = np.deg2rad(np.mean(points_latlng[:,0]))
    m_per_deg_lat = 111_132.954
    m_per_deg_lng = 111_132.954 * math.cos(mean_lat)
    x = points_latlng[:,1] * m_per_deg_lng
    y = points_latlng[:,0] * m_per_deg_lat
    return np.column_stack([x,y])

def build_distance_matrix_m(points_ll: List[Tuple[float,float]]) -> List[List[int]]:
    pts = np.array(points_ll, dtype=float)
    xy = latlng_to_local_xy_m(pts)
    n = len(xy)
    M = [[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i==j: 
                M[i][j]=0
            else:
                dx=xy[i,0]-xy[j,0]; dy=xy[i,1]-xy[j,1]
                M[i][j] = int(round(math.hypot(dx,dy)))
    return M

def meters_to_seconds(meters: int, speed_kmh: float) -> int:
    speed_mps = max(1e-6, speed_kmh*1000.0/3600.0)
    return int(round(meters/speed_mps))

def tsp_solve_order(points_ll: List[Tuple[float,float]], route_type: str="loop") -> List[int]:
    n = len(points_ll)
    if n <= 1: 
        return list(range(n))
    clat = sum(p[0] for p in points_ll)/n
    clng = sum(p[1] for p in points_ll)/n
    start_idx = min(range(n), key=lambda i: (points_ll[i][0]-clat)**2+(points_ll[i][1]-clng)**2)

    end_idx = start_idx
    if route_type == "path":
        end_idx = max(range(n), key=lambda i:(points_ll[i][0]-points_ll[start_idx][0])**2+(points_ll[i][1]-points_ll[start_idx][1])**2)
        if end_idx == start_idx and n>1: 
            end_idx=(start_idx+1)%n

    M = build_distance_matrix_m(points_ll)
    pywrapcp, routing_enums_pb2 = _lazy_import_ortools()
    manager = pywrapcp.RoutingIndexManager(n,1,[start_idx],[start_idx] if route_type=="loop" else [end_idx])
    routing = pywrapcp.RoutingModel(manager)

    def cb(i,j):
        a = manager.IndexToNode(i); b = manager.IndexToNode(j)
        return M[a][b]
    transit = routing.RegisterTransitCallback(cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)

    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(5)

    sol = routing.SolveWithParameters(p)
    if not sol:
        rem=set(range(n)); order=[start_idx]; rem.remove(start_idx); cur=start_idx
        while rem:
            nxt=min(rem, key=lambda j:M[cur][j]); order.append(nxt); rem.remove(nxt); cur=nxt
        if route_type=="loop": 
            order.append(start_idx)
        return order

    idx = routing.Start(0); order=[]
    while not routing.IsEnd(idx):
        order.append(manager.IndexToNode(idx))
        idx = sol.Value(routing.NextVar(idx))
    order.append(manager.IndexToNode(idx))
    return order

def solve_with_time_windows(points_ll, service_sec, tw_start_sec, tw_end_sec, route_type, speed_kmh, horizon_sec, time_limit_sec=15):
    n=len(points_ll)
    if n<=1: 
        return list(range(n)), [0]
    D = build_distance_matrix_m(points_ll)
    T = [[meters_to_seconds(D[i][j], speed_kmh) for j in range(n)] for i in range(n)]
    start_idx = int(np.argmin(tw_start_sec))
    end_idx   = start_idx if route_type=="loop" else int(np.argmax(tw_end_sec))
    if route_type=="path" and end_idx==start_idx and n>1: 
        end_idx=(start_idx+1)%n

    pywrapcp, routing_enums_pb2 = _lazy_import_ortools()
    manager = pywrapcp.RoutingIndexManager(n, 1, [start_idx], [start_idx] if route_type=="loop" else [end_idx])
    routing = pywrapcp.RoutingModel(manager)

    def time_cb(i,j):
        a=manager.IndexToNode(i); b=manager.IndexToNode(j)
        return T[a][b] + service_sec[a]
    transit = routing.RegisterTransitCallback(time_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)

    dim="Time"
    routing.AddDimension(transit, horizon_sec, horizon_sec, True, dim)
    time_dim = routing.GetDimensionOrDie(dim)
    time_dim.SetSpanCostCoefficientForAllVehicles(1)

    def set_range(idx, lb, ub):
        if idx is None or idx<0: 
            return
        v = time_dim.CumulVar(idx)
        if v is not None: 
            v.SetRange(int(lb), int(ub))

    ns=[]; ne=[]
    for s,e in zip(tw_start_sec, tw_end_sec):
        s2=max(0,int(s)); e2=int(horizon_sec if e is None else e)
        if e2 < s2: 
            s2, e2 = 0, int(horizon_sec)
        ns.append(s2); ne.append(e2)

    for node in range(n):
        if node==start_idx: 
            continue
        if route_type=="path" and node==end_idx: 
            continue
        set_range(manager.NodeToIndex(node), ns[node], ne[node])
    set_range(routing.Start(0), 0, horizon_sec)
    set_range(routing.End(0),   0, horizon_sec)

    for node in range(n):
        idx = manager.NodeToIndex(node); v = time_dim.CumulVar(idx)
        if v is not None: 
            routing.AddVariableMinimizedByFinalizer(v)

    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromSeconds(time_limit_sec)
    sol = routing.SolveWithParameters(p)
    if not sol: 
        return [], []

    idx = routing.Start(0); order, arrivals = [], []
    while not routing.IsEnd(idx):
        node = manager.IndexToNode(idx)
        order.append(node); arrivals.append(sol.Value(time_dim.CumulVar(idx)))
        idx = sol.Value(routing.NextVar(idx))
    node = manager.IndexToNode(idx)
    order.append(node); arrivals.append(sol.Value(time_dim.CumulVar(idx)))
    return order, arrivals

def route_metrics(points_ll: List[Tuple[float,float]],
                  order_idxs: List[int],
                  service_sec: List[int],
                  tw_start_sec: List[int],
                  tw_end_sec: List[int],
                  route_type: str,
                  speed_kmh: float) -> Tuple[int, int, List[int]]:
    if not order_idxs:
        return 0, 0, []
    D = build_distance_matrix_m(points_ll)
    ns = [max(0,int(s)) for s in tw_start_sec]
    ne = [int(e if e is not None else 10**9) for e in tw_end_sec]

    order = list(order_idxs)
    if route_type == "loop" and (len(order) < 2 or order[0] != order[-1]):
        order = order + [order[0]]

    t = 0
    travel_m = 0
    arrivals = []
    for k in range(len(order)):
        i = order[k]
        if t < ns[i]:
            t = ns[i]
        arrivals.append(int(t))
        t += int(service_sec[i])
        if k < len(order)-1:
            j = order[k+1]
            dm = D[i][j]
            travel_m += dm
            t += meters_to_seconds(dm, speed_kmh)
    total_seconds = int(t)
    return total_seconds, int(travel_m), arrivals

def run_kmeans(points, target_size, random_state, meta):
    pts_ll = np.array(points, float)
    n = len(pts_ll)
    k = max(1, min(n, (n + int(target_size) - 1) // int(target_size)))
    pts_xy = latlng_to_local_xy_m(pts_ll)
    KMeans = _lazy_import_sklearn()
    km = KMeans(n_clusters=k, init="k-means++", max_iter=300, n_init=10, random_state=int(random_state))
    labels = km.fit_predict(pts_xy).tolist()

    mean_lat = np.deg2rad(np.mean(pts_ll[:,0])) if len(pts_ll)>0 else 0.0
    m_per_deg_lat = 111_132.954
    m_per_deg_lng = 111_132.954 * math.cos(mean_lat)
    centers_xy = km.cluster_centers_
    centers_ll = np.column_stack([centers_xy[:,1]/m_per_deg_lat, centers_xy[:,0]/m_per_deg_lng]).tolist()

    sizes = {int(cl): int(np.sum(np.array(labels)==cl)) for cl in sorted(set(labels))}
    centroids = [{"cluster": i, "lat": float(centers_ll[i][0]), "lng": float(centers_ll[i][1])} for i in range(k)]
    points_dict = [{"address": m.get("address",""), "lat": float(m.get("lat")), "lng": float(m.get("lng")), "place_id": m.get("place_id","")} for m in meta]
    return {
        "labels": labels,
        "k": k,
        "target_size": int(target_size),
        "points": points_dict,
        "sizes": sizes,
        "centroids": centroids,
    }
