from django.shortcuts import render
from . import ml_engine


def _clamp_k(raw_k: str | None, default: int = 5) -> int:
    try:
        k = int(raw_k)
    except (TypeError, ValueError):
        return default
    return max(2, min(8, k))


def home(request):
    return render(request, "segmentation/home.html")


def data_view(request):
    df = ml_engine.load_customers()
    columns = list(df.columns)
    head_rows = df.head(10).to_dict(orient="records")
    head_tuples = [[row.get(col) for col in columns] for row in head_rows]
    describe_rows = (
        df.describe()
        .round(2)
        .reset_index()
        .rename(columns={"index": "metric"})
        .to_dict(orient="records")
    )
    return render(
        request,
        "segmentation/data.html",
        {
            "columns": columns,
            "head_tuples": head_tuples,
            "describe_rows": describe_rows,
        },
    )


def cluster_view(request):
    algorithm = request.GET.get("algorithm", "kmeans")
    k = _clamp_k(request.GET.get("k"), default=5)
    return render(
        request,
        "segmentation/cluster.html",
        {"algorithm": algorithm, "k": k},
    )


def result_view(request):
    algorithm = request.GET.get("algorithm", "kmeans")
    k = _clamp_k(request.GET.get("k"), default=5)
    data = ml_engine.run_clustering(algorithm, k)
    return render(request, "segmentation/result.html", data)


def compare_view(request):
    k = _clamp_k(request.GET.get("k"), default=5)
    data = ml_engine.compare_algorithms(k)
    return render(request, "segmentation/compare.html", data)