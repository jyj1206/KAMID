import torch
from sklearn.cluster import KMeans


def make_kernel_features(kernels):
    if kernels.ndim != 3:
        raise ValueError("Kernels must have shape (N, H, W).")
    if kernels.shape[0] == 0:
        raise ValueError("No kernels were provided.")

    features = kernels.detach().to(device="cpu", dtype=torch.float64).flatten(start_dim=1)
    if not torch.isfinite(features).all():
        raise ValueError("Kernels contain NaN or infinity.")

    norms = torch.linalg.vector_norm(features, dim=1, keepdim=True)
    if torch.any(norms == 0):
        raise ValueError("A kernel has zero L2 norm.")

    return (features / norms).numpy()


def cluster_kernels(kernels, n_clusters, seed, n_init, max_iter):
    features = make_kernel_features(kernels)
    if n_clusters < 1 or n_clusters > features.shape[0]:
        raise ValueError("The number of clusters must be between 1 and the number of kernels.")

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        max_iter=max_iter,
        random_state=seed,
        algorithm="lloyd",
    )
    labels = model.fit_predict(features)
    if len(set(labels.tolist())) != n_clusters:
        raise ValueError("K-means produced fewer clusters than requested. Check the estimated kernels.")

    counts = [(labels == cluster).sum().item() for cluster in range(n_clusters)]
    print(f"Cluster counts: {counts}")
    print(f"Five clusters with 20 images each: {counts == [20, 20, 20, 20, 20]}")

    return labels, model.cluster_centers_
