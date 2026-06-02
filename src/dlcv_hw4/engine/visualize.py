"""Report 視覺化：training curve、confusion matrix、還原樣例。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_training_curve(history, out_path):
    """history: {'stages':[{'epoch_log':[...], 'val_curve':[{'epoch':int,'psnr':float},...]}]}"""
    losses, boundaries, psnrs = [], [], []
    for st in history["stages"]:
        epoch_log = st.get("epoch_log", st.get("epoch_losses", []))
        epoch_losses = [e["total"] if isinstance(e, dict) else e for e in epoch_log]
        offset = len(losses)
        losses.extend(epoch_losses)
        boundaries.append(len(losses))
        for pt in st.get("val_curve", []):
            psnrs.append((offset + pt["epoch"] - 1, pt["psnr"]))
        if not st.get("val_curve") and "val_psnr" in st:
            psnrs.append((len(losses) - 1, st["val_psnr"]))
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(range(len(losses)), losses, "b-", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss", color="b")
    for b in boundaries[:-1]:
        ax1.axvline(b - 0.5, color="gray", ls="--", alpha=0.5)  # stage 邊界
    ax2 = ax1.twinx()
    xs, ys = zip(*psnrs)
    ax2.plot(xs, ys, "ro-", label="val PSNR")
    ax2.set_ylabel("val PSNR (dB)", color="r")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, labels, out_path):
    n = len(labels)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return cm


def save_restoration_grid(triples, out_path):
    """triples: [(degraded, restored, clean), ...]，每個為 (3,H,W) tensor 0-1。"""
    rows = len(triples)
    fig, axes = plt.subplots(rows, 3, figsize=(9, 3 * rows))
    if rows == 1:
        axes = axes[None, :]
    titles = ["degraded", "restored", "clean"]
    for r, triple in enumerate(triples):
        for c, img in enumerate(triple):
            arr = img.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            axes[r, c].imshow(arr)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles[c])
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
