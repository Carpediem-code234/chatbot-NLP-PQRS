"""Figuras de resultados de la Fase 2 (se guardan en results/figuras/)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay  # noqa: E402

from src.config import CLASES, RESULTS  # noqa: E402

FIGURAS = RESULTS / "figuras"
COLORES = {"train": "#cccccc", "val": "#8fb3d9", "test": "#3b70b5", "externo": "#d9822b"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 12, "axes.titleweight": "bold"})


def _guardar(fig, nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURAS / nombre, dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_f1_por_modelo(res: pd.DataFrame):
    """Barras de F1-macro por modelo y conjunto; incluye train para ver la brecha de sobreajuste."""
    conjuntos = [c for c in ["train", "val", "test", "externo"] if c in set(res.conjunto)]
    piv = res.pivot(index="modelo", columns="conjunto", values="F1_macro")[conjuntos]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    piv.plot.bar(ax=ax, color=[COLORES[c] for c in conjuntos], rot=0, width=0.75)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=8)
    ax.set(title="F1-macro por modelo y conjunto (train → val → test: brecha de generalización)",
           xlabel="", ylabel="F1-macro", ylim=(0, 1.1))
    ax.legend(title="conjunto", loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=4, frameon=False)
    _guardar(fig, "f1_por_modelo.png")


def fig_matrices_m3(modelo, test: pd.DataFrame, externo: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (titulo, X) in zip(axes, [("test (plantillas no vistas)", test), ("test externo (escrito a mano)", externo)]):
        ConfusionMatrixDisplay.from_predictions(X.tipo_pqrs, modelo.predict(X), labels=CLASES, ax=ax,
                                                cmap="Blues", colorbar=False, xticks_rotation=30)
        ax.set(title=f"M3 · {titulo}", xlabel="Predicho", ylabel="Real")
        ax.grid(False)
    _guardar(fig, "matrices_confusion_m3.png")


def fig_umbral(curvas: dict, tau: float):
    """curvas: {conjunto: DataFrame de evaluacion.curva_umbral}."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for conj, c in curvas.items():
        axes[0].plot(c.tau, c.accuracy_decididos, marker=".", label=conj, color=COLORES[conj])
        axes[1].plot(c.tau, c.cobertura, marker=".", label=conj, color=COLORES[conj])
    axes[0].set(title="Accuracy en mensajes que el modelo decide", xlabel="umbral τ")
    axes[1].set(title="Cobertura (mensajes que decide sin preguntar)", xlabel="umbral τ", ylim=(0, 1.05))
    for ax in axes:
        ax.axvline(tau, ls="--", color="gray")
        ax.legend()
    _guardar(fig, "umbral_tau.png")


def fig_robustez(rob: pd.DataFrame):
    larga = rob.melt(id_vars=["semilla", "modelo"], var_name="conjunto", value_name="F1_macro")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    sns.boxplot(larga, x="modelo", y="F1_macro", hue="conjunto", ax=ax,
                palette=[COLORES["test"], COLORES["externo"]])
    ax.set(title="F1-macro en 10 particiones agrupadas por plantilla", xlabel="", ylim=(0.5, 1.0))
    _guardar(fig, "robustez_10_particiones.png")


def fig_ajuste_m3(res: pd.DataFrame):
    """Mapa de calor del F1-macro de CV agrupada de M3 según C y rango de n-gramas de caracteres."""
    piv = (res.assign(C=res.params.map(lambda p: p["clf__estimator__C"]),
                      ngr=res.params.map(lambda p: str(tuple(p["feats__caracteres__tf__ngram_range"]))))
           .pivot(index="ngr", columns="C", values="mean_test_score"))
    fig, ax = plt.subplots(figsize=(8, 2.8))
    sns.heatmap(piv, annot=True, fmt=".3f", cmap="Greens", ax=ax, cbar=False)
    ax.set(title="M3 · F1-macro (CV agrupada) según C y n-gramas de caracteres",
           xlabel="C (SVM)", ylabel="n-gramas char")
    _guardar(fig, "m3_ajuste_hiperparametros.png")
