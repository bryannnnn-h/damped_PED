import numpy as np

def cross_product(v1, v2):
        return v1[0] * v2[1] - v1[1] * v2[0]

def get_intersection(p1, q1, p2, q2):

    r = q1 - p1
    s = q2 - p2
    r_len_sq = float(np.dot(r, r))
    s_len_sq = float(np.dot(s, s))
    denom = cross_product(r, s)

    if abs(denom) < 1e-8 * (r_len_sq * s_len_sq) ** 0.5:
        if r_len_sq < 1e-20:
            return None, False
        diff = p2 - p1
        cross_col = r[0] * diff[1] - r[1] * diff[0]
        if abs(cross_col) > 3.16e-3 * (r_len_sq ** 0.5):
            return None, False  # parallel but not collinear
        t_p2 = float(np.dot(p2 - p1, r)) / r_len_sq
        t_q2 = float(np.dot(q2 - p1, r)) / r_len_sq
        t_lo, t_hi = min(t_p2, t_q2), max(t_p2, t_q2)
        if max(0.0, t_lo) < min(1.0, t_hi) - 1e-9:
            pt = p2 if np.dot(p2 - p1, p2 - p1) <= np.dot(q2 - p1, q2 - p1) else q2
            return pt, True
        return None, False

    t = cross_product((p2 - p1), s) / denom
    u = cross_product((p2 - p1), r) / denom

    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * r, False
    return None, False


def find_closest_crossing(node_v, stub, state):
    
    p = stub.p 
    r = stub.q - p  

    other_p = []
    other_q = []

    for other_node, other_stubs in state.stubs.items():
        if other_node == node_v:
            continue
        for os in other_stubs.values():
            if os.edge_id == stub.edge_id:  
                continue
            other_p.append(os.p)
            other_q.append(os.q)

    if not other_p:
        return None, float('inf')

    P2 = np.array(other_p)   
    Q2 = np.array(other_q)
    S  = Q2 - P2
    D  = P2 - p               

    denom = r[0] * S[:, 1] - r[1] * S[:, 0]          
    safe  = np.abs(denom) >= 1e-10

    safe_denom = np.where(safe, denom, 1.0)
    t = (D[:, 0] * S[:, 1] - D[:, 1] * S[:, 0]) / safe_denom  # (N,)
    u = (D[:, 0] * r[1]    - D[:, 1] * r[0])    / safe_denom  # (N,)

    valid = safe & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)

    min_dist  = float('inf')
    closest_c = None

    if np.any(valid):
        pts   = p + t[valid, None] * r           
        dists = np.linalg.norm(pts - p, axis=1)  
        idx   = np.argmin(dists)
        min_dist  = float(dists[idx])
        closest_c = pts[idx]

    parallel = ~safe
    if np.any(parallel):
        r_len_sq = float(np.dot(r, r))
        if r_len_sq >= 1e-20:
            D_par  = D[parallel]
            P2_par = P2[parallel]
            Q2_par = Q2[parallel]

            cross_col = r[0] * D_par[:, 1] - r[1] * D_par[:, 0]
            collinear  = np.abs(cross_col) <= 1e-6 * (r_len_sq ** 0.5)

            if np.any(collinear):
                P2c = P2_par[collinear]
                Q2c = Q2_par[collinear]

                t_p2 = ((P2c - p) @ r) / r_len_sq  # (M,)
                t_q2 = ((Q2c - p) @ r) / r_len_sq
                t_lo = np.minimum(t_p2, t_q2)
                t_hi = np.maximum(t_p2, t_q2)

                overlap = np.maximum(0.0, t_lo) < np.minimum(1.0, t_hi) - 1e-10
                if np.any(overlap):
                    P2o = P2c[overlap]
                    Q2o = Q2c[overlap]
                    d_p2 = np.linalg.norm(P2o - p, axis=1)
                    d_q2 = np.linalg.norm(Q2o - p, axis=1)
                    pts_ov  = np.where(d_p2[:, None] <= d_q2[:, None], P2o, Q2o)
                    dists_ov = np.minimum(d_p2, d_q2)
                    idx_ov   = np.argmin(dists_ov)
                    if dists_ov[idx_ov] < min_dist:
                        min_dist  = float(dists_ov[idx_ov])
                        closest_c = pts_ov[idx_ov]

    return closest_c, min_dist