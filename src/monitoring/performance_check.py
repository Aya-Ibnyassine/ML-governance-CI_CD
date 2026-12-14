
import json
import sys

THRESHOLDS = {
    "pr_auc": 0.30,
    "recall": 0.55,
    "precision": 0.25
}


def check_performance(metrics: dict) -> bool:
    ok = True

    for name, seuil in THRESHOLDS.items():
        valeur = metrics[name]
        statut = "OK" if valeur >= seuil else "ECHEC"

        print(f"{name:10s} : {valeur:.3f} (seuil {seuil}) -> {statut}")
        ok = ok and valeur >= seuil

    return ok


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "metrics.json"

    try:
        with open(path, encoding="utf-8-sig") as f:
            metrics = json.load(f)

    except FileNotFoundError:
        print(f"Fichier introuvable : {path}")
        sys.exit(2)

    except (json.JSONDecodeError, KeyError) as e:
        print(f"Fichier invalide ou métrique manquante : {e}")
        sys.exit(2)

    go = check_performance(metrics)

    print("DECISION :", "GO" if go else "NO-GO")
    sys.exit(0 if go else 1)
