import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
os.environ.setdefault("PYTHONFAULTHANDLER", "1")

# ---- Tunable timeouts for VRPTW (good for Docker) ----
VRPTW_TIME_LIMIT_SEC   = int(os.getenv("VRPTW_TIME_LIMIT_SEC", "12"))   # OR-Tools internal limit
VRPTW_HARD_TIMEOUT_SEC = int(os.getenv("VRPTW_HARD_TIMEOUT_SEC", "25"))  # child-process hard kill

import multiprocessing as mp
try:
    mp.set_start_method("spawn")
except RuntimeError:
    pass

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Union
import numpy as np

from compute import run_kmeans, solve_with_time_windows, tsp_solve_order, route_metrics

app = FastAPI(title="VRPTW Planner API", version="1.2.0")

class Point(BaseModel):
    address: str
    lat: float
    lng: float
    place_id: Optional[str] = ""

@app.get("/health")
def health():
    return {"ok": True}

# ----------------- /cluster -----------------

class ClusterReq(BaseModel):
    points: List[Point]
    target_size: int = 10
    random_state: int = 42

@app.post("/cluster")
def cluster(req: ClusterReq):
    return run_kmeans(
        points=[(p.lat, p.lng) for p in req.points],
        target_size=req.target_size,
        random_state=req.random_state,
        meta=[p.model_dump() for p in req.points],
    )

# ----------------- Guarded VRPTW runner -----------------

def _vrptw_worker(args, q):
    try:
        points_ll, svc, tws, twe, route_type, speed_kmh, horizon_sec, time_limit_sec = args
        from compute import solve_with_time_windows as _solve
        order, arrivals = _solve(points_ll, svc, tws, twe, route_type, speed_kmh, horizon_sec, time_limit_sec=time_limit_sec)
        q.put(("ok", (order, arrivals)))
    except Exception as e:
        q.put(("err", repr(e)))

def solve_vrptw_guarded(points_ll, svc, tws, twe, route_type, speed_kmh, horizon_sec, *,
                        time_limit_sec=VRPTW_TIME_LIMIT_SEC, hard_timeout_sec=VRPTW_HARD_TIMEOUT_SEC):
    q = mp.Queue()
    args = (points_ll, svc, tws, twe, route_type, speed_kmh, horizon_sec, time_limit_sec)
    p = mp.Process(target=_vrptw_worker, args=(args, q))
    p.start()
    p.join(hard_timeout_sec)
    if p.is_alive():
        p.terminate()
        p.join(1)
        return None, None, "timeout"
    if not q.empty():
        status, payload = q.get()
        if status == "ok":
            return payload[0], payload[1], None
        else:
            return None, None, payload
    return None, None, "no-result"

# ----------------- /routes -----------------

class RoutesReq(BaseModel):
    points: List[Point]
    labels: List[int]
    k: int
    route_type_key: str
    tw: Dict[str, Dict[str, Union[int, bool]]]
    speed_kmh: float
    horizon_sec: int
    default_service_min: int
    enforce_all_tw: bool = False

@app.post("/routes")
def routes(req: RoutesReq):
    pts = [p.model_dump() for p in req.points]
    labs = list(map(int, req.labels))
    k = int(req.k)

    routes_out = []
    for cl_id in range(k):
        idxs = [i for i, l in enumerate(labs) if int(l) == cl_id]
        if len(idxs) <= 1:
            ordered_points = [pts[i] for i in idxs]
            routes_out.append({
                "cluster": cl_id, "run_id": 1, "order": idxs[:],
                "ordered_points": ordered_points, "arrivals": []
            })
            continue

        cl_pts = [pts[i] for i in idxs]
        cl_ll  = [(p["lat"], p["lng"]) for p in cl_pts]

        pri_present = any(((req.tw.get(p.get("place_id", "")) or {}).get("priority", False)) for p in cl_pts)
        enforce_windows = bool(req.enforce_all_tw or pri_present)

        svc, tws, twe = [], [], []
        for p in cl_pts:
            cfg = req.tw.get(p.get("place_id", "")) or {}
            svc.append(int(cfg.get("service_min", req.default_service_min)) * 60)
            if enforce_windows:
                tws.append(max(0, cfg.get("start_min", 9*60) * 60))
                twe.append(max(0, cfg.get("end_min",   12*60) * 60))
            else:
                tws.append(0); twe.append(req.horizon_sec)

        route_type = "loop" if req.route_type_key == "loop" else "path"

        if enforce_windows:
            order_local, arrivals, err = solve_vrptw_guarded(
                cl_ll, svc, tws, twe, route_type,
                float(req.speed_kmh), int(req.horizon_sec),
                time_limit_sec=VRPTW_TIME_LIMIT_SEC, hard_timeout_sec=VRPTW_HARD_TIMEOUT_SEC
            )
            if err or not order_local:
                order_local = tsp_solve_order(cl_ll, route_type=route_type)
                arrivals = []
        else:
            order_local = tsp_solve_order(cl_ll, route_type=route_type)
            arrivals = []

        order_global   = [idxs[i] for i in order_local]
        ordered_points = [pts[i] for i in order_global]
        routes_out.append({
            "cluster": cl_id, "run_id": 1, "order": order_global,
            "ordered_points": ordered_points, "arrivals": arrivals
        })

    return {"routes": routes_out}

# ----------------- /slots -----------------

class SlotsReq(BaseModel):
    clusters: Dict[str, Any]
    routes: List[Dict[str, Any]]
    tw: Dict[str, Dict[str, Union[int, bool]]]
    route_type_key: str
    speed_kmh: float
    horizon_sec: int
    default_service_min: int
    enforce_all_tw: bool
    cost: Dict[str, float]
    candidate: Point
    slot_len_min: int

def _money_cost(delta_sec: float, delta_km: float, cost: Dict[str, float]) -> float:
    labour = (delta_sec / 3600.0) * float(cost.get("labour_per_h", 40.0))
    vehicle = max(0.0, delta_km) * float(cost.get("vehicle_per_km", 0.7))
    fixed = float(cost.get("fixed_stop", 3.0))
    return max(0.0, labour + vehicle + fixed)

@app.post("/slots")
def slots(req: SlotsReq):
    clusters = req.clusters
    routes   = req.routes
    pts_all  = clusters["points"]
    labs_all = clusters["labels"]

    cand_point = req.candidate.model_dump()
    route_type = "loop" if req.route_type_key == "loop" else "path"

    out_slots = []
    for rr in routes:
        cl_id = int(rr["cluster"])
        idxs  = [i for i, l in enumerate(labs_all) if int(l) == cl_id]
        cl_pts = [pts_all[i] for i in idxs]
        cl_ll  = [(p["lat"], p["lng"]) for p in cl_pts]

        pri_present = any(((req.tw.get(p.get("place_id", "")) or {}).get("priority", False)) for p in cl_pts + [cand_point])
        enforce_windows = bool(req.enforce_all_tw or pri_present)

        svc, tws, twe = [], [], []
        for p in cl_pts:
            cfg = req.tw.get(p.get("place_id", "")) or {}
            svc.append(int(cfg.get("service_min", req.default_service_min)) * 60)
            if enforce_windows:
                tws.append(max(0, cfg.get("start_min", 9*60) * 60))
                twe.append(max(0, cfg.get("end_min",   12*60) * 60))
            else:
                tws.append(0); twe.append(req.horizon_sec)

        cfg_c = req.tw.get(cand_point.get("place_id", "")) or {}
        svc_c = int(cfg_c.get("service_min", req.default_service_min)) * 60
        tws_c = max(0, cfg_c.get("start_min", 9*60) * 60) if enforce_windows else 0
        twe_c = max(0, cfg_c.get("end_min",   12*60) * 60) if enforce_windows else req.horizon_sec

        # Base metrics on the existing run ordering
        base_order_global = rr["order"]
        base_points = [pts_all[i] for i in base_order_global]
        base_ll     = [(p["lat"], p["lng"]) for p in base_points]
        svc_base, tws_base, twe_base = [], [], []
        for p in base_points:
            cfg = req.tw.get(p.get("place_id", "")) or {}
            svc_base.append(int(cfg.get("service_min", req.default_service_min)) * 60)
            if enforce_windows:
                tws_base.append(max(0, cfg.get("start_min", 9*60) * 60))
                twe_base.append(max(0, cfg.get("end_min",   12*60) * 60))
            else:
                tws_base.append(0); twe_base.append(req.horizon_sec)

        base_total_sec, base_travel_m, _ = route_metrics(
            base_ll, list(range(len(base_ll))), svc_base, tws_base, twe_base, route_type, float(req.speed_kmh)
        )

        # Candidate included
        cl_pts_plus = cl_pts + [cand_point]
        cl_ll_plus  = cl_ll + [(cand_point["lat"], cand_point["lng"])]
        svc_plus    = svc + [svc_c]
        tws_plus    = tws + [tws_c]
        twe_plus    = twe + [twe_c]

        # Try VRPTW first (guarded)
        order_local, arrivals, err = solve_vrptw_guarded(
            cl_ll_plus, svc_plus, tws_plus, twe_plus,
            route_type, float(req.speed_kmh), int(req.horizon_sec),
            time_limit_sec=VRPTW_TIME_LIMIT_SEC, hard_timeout_sec=VRPTW_HARD_TIMEOUT_SEC
        )

        if err or not order_local:
            # ---- Fallback: TSP-based slot (no TWs) so we still present options ----
            tsp_order = tsp_solve_order(cl_ll_plus, route_type=route_type)
            new_points_order = [cl_pts_plus[i] for i in tsp_order]
            new_ll_order     = [(p["lat"], p["lng"]) for p in new_points_order]

            # Use wide-open windows to compute arrivals for pricing
            svc_new = [int((req.tw.get(p.get("place_id", "")) or {}).get("service_min", req.default_service_min)) * 60
                       for p in new_points_order]
            tws_new = [0] * len(new_points_order)
            twe_new = [req.horizon_sec] * len(new_points_order)

            _, new_travel_m, arrivals_fallback = route_metrics(
                new_ll_order, list(range(len(new_ll_order))),
                svc_new, tws_new, twe_new, route_type, float(req.speed_kmh)
            )
            # Candidate index is last in cl_ll_plus, find its pos in tsp_order
            cand_local_idx = len(cl_ll_plus) - 1
            try:
                pos_in_sol = tsp_order.index(cand_local_idx)
                cand_arrival = int(arrivals_fallback[pos_in_sol])
            except ValueError:
                continue

            # Price deltas
            # Note: recompute total seconds with svc_new/tws_new/twe_new
            new_total_sec, new_travel_m2, _ = route_metrics(
                new_ll_order, list(range(len(new_ll_order))),
                svc_new, tws_new, twe_new, route_type, float(req.speed_kmh)
            )
            delta_sec = max(0, new_total_sec - base_total_sec)
            delta_km  = max(0.0, (new_travel_m2 - base_travel_m) / 1000.0)
            price     = _money_cost(delta_sec, delta_km, {
                "labour_per_h": req.cost.get("labour_per_h", 40.0),
                "vehicle_per_km": req.cost.get("vehicle_per_km", 0.7),
                "fixed_stop": req.cost.get("fixed_stop", 3.0),
            })

            out_slots.append({
                "cluster": cl_id,
                "run_id": int(rr.get("run_id", 1)),
                "price": float(round(price, 2)),
                "delta_sec": int(delta_sec),
                "delta_km": float(round(delta_km, 2)),
                "arrival_sec": int(cand_arrival),
                "end_sec": int(cand_arrival + max(60, svc_c)),
                "new_points_order": new_points_order,
            })
            continue

        # ---- VRPTW success path ----
        cand_local_idx = len(cl_ll_plus) - 1
        try:
            pos_in_sol = order_local.index(cand_local_idx)
            cand_arrival = int(arrivals[pos_in_sol])
        except ValueError:
            # Candidate missing in solution; skip
            continue

        new_points_order = [cl_pts_plus[i] for i in order_local]
        new_ll_order     = [(p["lat"], p["lng"]) for p in new_points_order]

        if enforce_windows:
            tws_new = [max(0, (req.tw.get(p.get("place_id", "")) or {}).get("start_min", 9*60) * 60) for p in new_points_order]
            twe_new = [max(0, (req.tw.get(p.get("place_id", "")) or {}).get("end_min",   12*60) * 60) for p in new_points_order]
        else:
            tws_new = [0] * len(new_points_order)
            twe_new = [req.horizon_sec] * len(new_points_order)
        svc_new = [int((req.tw.get(p.get("place_id", "")) or {}).get("service_min", req.default_service_min)) * 60 for p in new_points_order]

        new_total_sec, new_travel_m, _ = route_metrics(
            new_ll_order, list(range(len(new_ll_order))),
            svc_new, tws_new, twe_new, route_type, float(req.speed_kmh)
        )

        delta_sec = max(0, new_total_sec - base_total_sec)
        delta_km  = max(0.0, (new_travel_m - base_travel_m) / 1000.0)
        price     = _money_cost(delta_sec, delta_km, {
            "labour_per_h": req.cost.get("labour_per_h", 40.0),
            "vehicle_per_km": req.cost.get("vehicle_per_km", 0.7),
            "fixed_stop": req.cost.get("fixed_stop", 3.0),
        })

        out_slots.append({
            "cluster": cl_id,
            "run_id": int(rr.get("run_id", 1)),
            "price": float(round(price, 2)),
            "delta_sec": int(delta_sec),
            "delta_km": float(round(delta_km, 2)),
            "arrival_sec": int(cand_arrival),
            "end_sec": int(cand_arrival + max(60, svc_c)),
            "new_points_order": new_points_order,
        })

    out_slots.sort(key=lambda x: (x["price"], x["arrival_sec"]))
    return {"slots": out_slots}

# ----------------- /book -----------------

class BookReq(BaseModel):
    clusters: Dict[str, Any]
    routes: List[Dict[str, Any]]
    candidate: Point
    route_type_key: str
    tw: Dict[str, Dict[str, Union[int, bool]]]
    speed_kmh: float
    horizon_sec: int
    default_service_min: int
    enforce_all_tw: bool
    target_cluster: int
    chosen_run_id: int

@app.post("/book")
def book(req: BookReq):
    clusters = req.clusters
    routes   = req.routes
    candidate = req.candidate.model_dump()

    clusters["points"].append(candidate)
    clusters["labels"].append(int(req.target_cluster))

    idxs = [i for i, l in enumerate(clusters["labels"]) if int(l) == int(req.target_cluster)]
    cl_pts = [clusters["points"][i] for i in idxs]
    cl_ll  = [(p["lat"], p["lng"]) for p in cl_pts]

    pri_present = any(((req.tw.get(p.get("place_id", "")) or {}).get("priority", False)) for p in cl_pts)
    enforce_windows = bool(req.enforce_all_tw or pri_present)

    svc, tws, twe = [], [], []
    for p in cl_pts:
        cfg = req.tw.get(p.get("place_id", "")) or {}
        svc.append(int(cfg.get("service_min", req.default_service_min)) * 60)
        if enforce_windows:
            tws.append(max(0, cfg.get("start_min", 9*60) * 60))
            twe.append(max(0, cfg.get("end_min",   12*60) * 60))
        else:
            tws.append(0); twe.append(req.horizon_sec)

    route_type = "loop" if req.route_type_key == "loop" else "path"
    if enforce_windows:
        order_local, arrivals, err = solve_vrptw_guarded(
            cl_ll, svc, tws, twe, route_type, float(req.speed_kmh), int(req.horizon_sec),
            time_limit_sec=VRPTW_TIME_LIMIT_SEC, hard_timeout_sec=VRPTW_HARD_TIMEOUT_SEC
        )
        if err or not order_local:
            order_local = tsp_solve_order(cl_ll, route_type=route_type)
            arrivals = []
    else:
        order_local = tsp_solve_order(cl_ll, route_type=route_type)
        arrivals = []

    order_global   = [idxs[i] for i in order_local]
    ordered_points = [clusters["points"][i] for i in order_global]

    replaced = False
    for i, rr in enumerate(routes):
        if int(rr.get("cluster", -1)) == int(req.target_cluster) and int(rr.get("run_id", 1)) == int(req.chosen_run_id):
            routes[i] = {
                "cluster": int(req.target_cluster),
                "run_id": int(req.chosen_run_id),
                "order": order_global,
                "ordered_points": ordered_points,
                "arrivals": arrivals
            }
            replaced = True
            break
    if not replaced:
        routes.append({
            "cluster": int(req.target_cluster),
            "run_id": int(req.chosen_run_id),
            "order": order_global,
            "ordered_points": ordered_points,
            "arrivals": arrivals
        })

    sizes = clusters.get("sizes", {})
    sizes[int(req.target_cluster)] = len([1 for l in clusters["labels"] if int(l) == int(req.target_cluster)])
    clusters["sizes"] = sizes
    lat_mean = float(np.mean([p["lat"] for p in cl_pts] or [0.0]))
    lng_mean = float(np.mean([p["lng"] for p in cl_pts] or [0.0]))
    centroids = clusters.get("centroids", [])
    if not centroids or len(centroids) < int(clusters.get("k", 1)):
        centroids = [{"cluster": c, "lat": lat_mean, "lng": lng_mean} for c in range(int(clusters.get("k", 1)))]
    centroids[int(req.target_cluster)] = {"cluster": int(req.target_cluster), "lat": lat_mean, "lng": lng_mean}
    clusters["centroids"] = centroids

    return {"clusters": clusters, "routes": routes, "updated_cluster": int(req.target_cluster)}
