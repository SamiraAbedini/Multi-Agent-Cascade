import json
import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()


def get_client(openai_api_key=os.environ.get('OPENAI_API_KEY', 'EMPTY'), backend='openai', base_url=None):
    """
    Get a client for LLM inference.
    
    Args:
        openai_api_key: API key for OpenAI (default from env)
        backend: 'openai' or 'vllm' (default: 'openai')
        base_url: Base URL for vLLM server (e.g., 'http://localhost:8000/v1')
    
    Returns:
        OpenAI-compatible client
    """
    if backend == 'vllm':
        if base_url is None:
            base_url = os.environ.get('VLLM_BASE_URL', 'http://localhost:8000/v1')
        client = OpenAI(
            api_key=openai_api_key,  # vLLM doesn't require a real key but needs something
            base_url=base_url
        )
    else:
        client = OpenAI(api_key=openai_api_key)
    return client


def create_directory(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def create_file(path):
    if not os.path.exists(path):
        with open(path, 'w') as f:
            f.write('')


def generate_adj(n, graph_type):
    """
    Return an n x n adjacency matrix (0/1) for the requested graph_type.

    Supported types:
      - "complete"   : complete graph K_n
      - "tree"       : binary tree in array layout (0-based)
      - "chain"      : path graph P_n
      - "circle"     : cycle graph C_n
      - "star"       : (your original) hub at 0 PLUS a ring among leaves (a wheel W_n)
      - "pure_star"  : hub at 0, leaves connect ONLY to hub (true star S_n)
    """
    if n < 2:
        # trivial graph
        return np.zeros((n, n), dtype=int)

    if graph_type == "complete":
        adj_matrix = np.ones((n, n), dtype=int)
        np.fill_diagonal(adj_matrix, 0)

    elif graph_type == "tree":
        adj_matrix = np.zeros((n, n), dtype=int)
        for i in range(n):
            left_child = 2 * i + 1
            right_child = 2 * i + 2
            if left_child < n:
                adj_matrix[i, left_child] = 1
                adj_matrix[left_child, i] = 1
            if right_child < n:
                adj_matrix[i, right_child] = 1
                adj_matrix[right_child, i] = 1

    elif graph_type == "chain":
        adj_matrix = np.zeros((n, n), dtype=int)
        for i in range(n - 1):
            adj_matrix[i, i + 1] = 1
            adj_matrix[i + 1, i] = 1

    elif graph_type == "circle":
        adj_matrix = np.zeros((n, n), dtype=int)
        for i in range(n):
            j = (i + 1) % n
            adj_matrix[i, j] = 1
            adj_matrix[j, i] = 1

    elif graph_type == "pure_star":
        # True star S_n: hub=0, leaves 1..n-1, NO leaf–leaf edges
        adj_matrix = np.zeros((n, n), dtype=int)
        for i in range(1, n):
            adj_matrix[0, i] = 1
            adj_matrix[i, 0] = 1

    elif graph_type == "star":
        # Your original implementation: hub at 0, plus a ring among leaves → wheel W_n
        adj_matrix = np.zeros((n, n), dtype=int)
        # hub connections
        for i in range(1, n):
            adj_matrix[0, i] = 1
            adj_matrix[i, 0] = 1
        # ring over leaves (1..n-1)
        for i in range(1, n - 1):
            adj_matrix[i, i + 1] = 1
            adj_matrix[i + 1, i] = 1
        adj_matrix[1, n - 1] = 1
        adj_matrix[n - 1, 1] = 1

    else:
        raise ValueError(f"Unknown graph_type '{graph_type}'. "
                         "Valid: complete, tree, chain, circle, star, pure_star")

    return adj_matrix


def get_dataset(ds_path):
    dataset = []
    with open(ds_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for line in lines:
            item = eval(line.strip())  # keeping your original behavior
            dataset.append(item)
    return dataset
