import open3d as o3d
import numpy as np
import argparse


def remove_outliers(pcd, nb_neighbors=30, std_ratio=2.0):
    """
    Statistical outlier removal
    """
    cl, ind = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )
    return pcd.select_by_index(ind)


def keep_largest_cluster(pcd, eps=0.03, min_points=20):
    """
    DBSCAN clustering
    Keep largest cluster only
    """
    points = np.asarray(pcd.points)
    labels = np.array(
        pcd.cluster_dbscan(
            eps=eps,
            min_points=min_points,
            print_progress=True
        )
    )

    if labels.max() < 0:
        print("No cluster found")
        return pcd

    largest_cluster = -1
    largest_count = 0

    for i in range(labels.max() + 1):
        count = np.sum(labels == i)
        if count > largest_count:
            largest_count = count
            largest_cluster = i

    indices = np.where(labels == largest_cluster)[0]
    return pcd.select_by_index(indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="cleaned.ply")
    args = parser.parse_args()

    print("Loading point cloud...")
    pcd = o3d.io.read_point_cloud(args.input)

    print("Original points:", len(pcd.points))

    # Step 1
    pcd = remove_outliers(pcd)
    print("After outlier removal:", len(pcd.points))

    # Step 2
    bbox = pcd.get_axis_aligned_bounding_box()
    diag = np.linalg.norm(bbox.get_extent())

    eps = diag * 0.02
    print("DBSCAN eps:", eps)

    pcd = keep_largest_cluster(pcd, eps=eps)
    print("After clustering:", len(pcd.points))

    o3d.io.write_point_cloud(args.output, pcd)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()