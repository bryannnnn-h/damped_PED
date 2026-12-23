import numpy as np

class Stub:
    def __init__(self, p, q, edge_id, owner_node):
        self.p = np.array(p, dtype=float)  
        self.q = np.array(q, dtype=float)  
        self.edge_id = edge_id             
        self.owner_node = owner_node       

    def get_length(self):
        return np.linalg.norm(self.q - self.p)

class GraphState:
    def __init__(self):
        self.nodes = []
        self.positions = {}
        self.edge_list = []  
        self.adj = {}       
        self.stubs = {}     
        self.delta = 0.25

    def add_edge(self, u, v):
       
        if u not in self.nodes: 
            self.nodes.append(u)
        if u not in self.adj:
            self.adj[u] = []
            
        if v not in self.nodes: 
            self.nodes.append(v)
        if v not in self.adj:
            self.adj[v] = []

        edge = tuple(sorted((u, v)))
        if edge not in self.edge_list:
            self.edge_list.append(edge)
            self.adj[u].append(v)
            self.adj[v].append(u)

    def update_all_stubs(self):
        self.stubs = {node: {} for node in self.nodes}
        if not self.edge_list:
            return

        us = [u for u, v in self.edge_list]
        vs = [v for u, v in self.edge_list]

        P_u = np.array([self.positions[u] for u in us])   
        P_v = np.array([self.positions[v] for v in vs])   
        vec = P_v - P_u                                    
        Q_u = P_u + self.delta * vec                             
        Q_v = P_v - self.delta * vec                             

        for i, (u, v) in enumerate(self.edge_list):
            edge = tuple(sorted((u, v)))
            self.stubs[u][edge] = Stub(P_u[i], Q_u[i], edge, u)
            self.stubs[v][edge] = Stub(P_v[i], Q_v[i], edge, v)

    def update_node_related_stubs(self, v):

        p_v = self.positions[v]
        
        for u in self.adj[v]:
            p_u = self.positions[u]
            vec_vu = p_u - p_v 
            edge = tuple(sorted((u, v)))
            
            self.stubs[v][edge].p = p_v
            self.stubs[v][edge].q = p_v + self.delta * vec_vu
            
            self.stubs[u][edge].p = p_u
            self.stubs[u][edge].q = p_u - self.delta * vec_vu