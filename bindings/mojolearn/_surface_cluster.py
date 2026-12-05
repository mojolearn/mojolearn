"""THE CLUSTER LANE'S HOST SURFACE FRAGMENT.

Owned by the `cluster` expansion lane and merged by host_surface.py at import
(`EXPANSION_LANES`). Literal data only: no imports, no calls but dict(...).
The names this lane may declare are its own:

  GPU_BINDINGS          ("_mojolearn_x_cluster",) once bindings/build_x_cluster.sh builds
                        it; every packaging list then carries it
                        (`host_surface.py --expansion-gpu-bindings`)
  FAMILIES              (dict(family="x_cluster", binding="_mojolearn_x_cluster_host",
                        routes="_mojolearn_x_cluster", ...),), the same keys as a
                        family in host_surface.FAMILIES
  TRAINING_LANE_NAMES   {lane: "the name the docs use"} for the family's training_lanes
  PUBLIC_PENDING_LANES  {lane: "no reference"} until a release record admits it
"""
GPU_BINDINGS = ("_mojolearn_x_cluster",)
FAMILIES = (
    dict(
        family="x_cluster",
        binding="_mojolearn_x_cluster_host",
        routes="_mojolearn_x_cluster",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=("x-cluster-minibatch-kmeans", "x-cluster-bisecting-kmeans", "x-cluster-meanshift", "x-cluster-optics", "x-cluster-affinity-propagation", "x-cluster-bgmm",
                        "x-cluster-minibatch-options", "x-cluster-bisecting-options", "x-cluster-meanshift-binned", "x-cluster-optics-metrics", "x-cluster-ap-precomputed", "x-cluster-bgmm-inits", "x-cluster-bgmm-covtypes", "x-cluster-minibatch-partial", "x-cluster-gmm-options", "x-cluster-dbscan-metrics", "x-cluster-hdbscan-epsilon", "x-cluster-kmeans-init", "x-cluster-agglo-linkages", "x-cluster-agglo-connectivity", "x-cluster-spectral-affinities",
                        # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table was admitted;
                        # RECORD OWED: the release's one verification records them
                        # lane sc-stats-1 (2026-11-28): Harmony; RECORD OWED
                        "x-cluster-harmony",
                        # lane flowsom-1 (2026-11-29): SelfOrganizingMap, FlowSOM; RECORD OWED
                        "x-cluster-som", "x-cluster-flowsom",
                        "check-generic-cluster",
                        "generic-attrs-cluster",
                        "generic-digest-cluster",
                        "generic-params-cluster",
                        "generic-pickle-cluster",
                        "x-cluster-affinity-propagation-fit-predict",
                        "x-cluster-bgmm-fit-predict",
                        "x-cluster-bgmm-score",
                        "x-cluster-bisecting-kmeans-fit-calls",
                        "x-cluster-bisecting-kmeans-score",
                        "x-cluster-meanshift-fit-predict",
                        "x-cluster-minibatch-kmeans-fit-calls",
                        "x-cluster-minibatch-kmeans-score",
                        "x-cluster-optics-fit-predict",),
        inference_lanes=(),
        forest_kinds=(),
        classes=("MiniBatchKMeans", "BisectingKMeans", "MeanShift", "OPTICS", "AffinityPropagation", "BayesianGaussianMixture"),
        display="the cluster expansion lane (MiniBatchKMeans, BisectingKMeans, MeanShift, OPTICS, AffinityPropagation)",
        host_modules=(
            "x_cluster/host/host_ops.mojo", "x_cluster/bodies.mojo", "x_cluster/ops.mojo",
            "x_cluster/common.mojo", "x_cluster/entries.mojo", "x_cluster/out.mojo",
            "x_cluster/minibatch.mojo", "x_cluster/bisect.mojo", "x_cluster/meanshift.mojo", "x_cluster/optics.mojo", "x_cluster/affinity.mojo", "x_cluster/bgmm.mojo", "x_cluster/agglo.mojo", "x_cluster/spectral_assign.mojo", "x_cluster/post_bodies.mojo", "x_cluster/tree_cut.mojo",
            "x_cluster/harmony.mojo", "x_cluster/harmony_bodies.mojo", "x_cluster/harmony_dispatch.mojo", "x_cluster/harmony_host.mojo",
            "x_cluster/flowsom.mojo", "x_cluster/flowsom_bodies.mojo", "x_cluster/flowsom_dispatch.mojo", "x_cluster/flowsom_host.mojo",
        ),
        exports=(
            # manifest sync (lane import-fix-entry-probes, 2026-11-12): registered in the binding source
            "cluster_centroid_fit_native_api_v1", "kmeans_variants_native_api_v1", "optics_fit_native_api_v1",
            "x_cluster_host_numeric_mode", "x_cluster_host_vendor", "x_cluster_host_column",
            "spectral_assign_native_api_v1", "x_cluster_host_sabotage", "x_cluster_call", "x_cluster_numeric_mode", "x_cluster_vendor",
            # manifest sync (lane ne1-k-fail-b, 2026-11-07): registered in the binding source
            "hierarchy_cluster_native_api_v1",
            # the typed BGMM transport the mixture door calls (lane thin-unpack-mixture-cluster)
            "bgmm_native_api_v1",
            # Harmony's typed fit table (lane sc-stats-1, core/harmony_api.mojo)
            "harmony_native_api_v1",
            # FlowSOM's typed table (lane flowsom-1, core/flowsom_api.mojo)
            "flowsom_native_api_v1",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the cluster expansion lane's CPU route (x_cluster/, lane/algos-cluster).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {"x-cluster-minibatch-kmeans": "MiniBatchKMeans",
                       "x-cluster-bisecting-kmeans": "BisectingKMeans",
                       "x-cluster-meanshift": "MeanShift",
                       "x-cluster-optics": "OPTICS",
                       "x-cluster-affinity-propagation": "AffinityPropagation",
                       "x-cluster-bgmm": "BayesianGaussianMixture",
                       "x-cluster-harmony": "Harmony",
                       "x-cluster-som": "SelfOrganizingMap",
                       "x-cluster-flowsom": "FlowSOM",
                       "x-cluster-minibatch-options": "MiniBatchKMeans options",
                       "x-cluster-bisecting-options": "BisectingKMeans options",
                       "x-cluster-meanshift-binned": "MeanShift bin seeding",
                       "x-cluster-optics-metrics": "OPTICS metrics",
                       "x-cluster-ap-precomputed": "AffinityPropagation precomputed",
                       "x-cluster-bgmm-inits": "BayesianGaussianMixture inits",
                       "x-cluster-bgmm-covtypes": "BayesianGaussianMixture covariance types",
                       "x-cluster-minibatch-partial": "MiniBatchKMeans partial_fit",
                       "x-cluster-gmm-options": "GaussianMixture options",
                       "x-cluster-dbscan-metrics": "DBSCAN cosine and precomputed metrics",
                       "x-cluster-hdbscan-epsilon": "HDBSCAN cluster_selection_epsilon",
                       "x-cluster-kmeans-init": "KMeans array and callable init",
                       "x-cluster-agglo-linkages": "AgglomerativeClustering linkages and metrics",
                       "x-cluster-agglo-connectivity": "AgglomerativeClustering connectivity",
                       "x-cluster-spectral-affinities": "SpectralClustering affinities and assign_labels",
    # w3-fix-13-s2 (2026-11-25): lanes added since the shipped table (RECORD OWED)
    "check-generic-cluster": "estimator.check across devices for every public clustering class",
    "generic-attrs-cluster": "the fitted attributes and properties of every public clustering class",
    "generic-digest-cluster": "digest_ and training_digest_ of every public clustering class",
    "generic-params-cluster": "get_params, set_params and clone round trips of every public clustering class",
    "generic-pickle-cluster": "pickle, deepcopy and clone-refit round trips of every public clustering class",
    "x-cluster-affinity-propagation-fit-predict": "AffinityPropagation: fit_predict",
    "x-cluster-bgmm-fit-predict": "BayesianGaussianMixture: fit_predict",
    "x-cluster-bgmm-score": "BayesianGaussianMixture: score",
    "x-cluster-bisecting-kmeans-fit-calls": "BisectingKMeans: fit call forms",
    "x-cluster-bisecting-kmeans-score": "BisectingKMeans: score",
    "x-cluster-meanshift-fit-predict": "MeanShift: fit_predict",
    "x-cluster-minibatch-kmeans-fit-calls": "MiniBatchKMeans: fit call forms",
    "x-cluster-minibatch-kmeans-score": "MiniBatchKMeans: score",
    "x-cluster-optics-fit-predict": "OPTICS: fit_predict",}
PUBLIC_PENDING_LANES = {}
