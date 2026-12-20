"""Auditoria local do particionamento congelado SKAB V2 (somente manifestos).

Uso: python tools/audit_partition_v2.py /caminho/00_protocolo_compartilhado_C1_C2
Não lê séries de sensores, treina modelos ou modifica arquivos.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED = {
    "SKAB_V2_B_split_manifest.csv": "b7d124b8a042ff7ba6bc6bf16ffea5010f10ec722a5a8a376ce8f02aa5e7ebd6",
    "SKAB_V2_internal_cv_manifest.csv": "ea440bad96b842b809c5d9dd88d4336899d9c81030fd1b464c4f5a5f6c45257c",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def audit(directory):
    lock = json.loads((directory / "SKAB_V2_protocol_lock.json").read_text(encoding="utf-8"))
    require((lock["protocol_version"], lock["scenario"], lock["candidate_id"]) ==
            ("SKAB_V2", "B_V2", "P01_00001"), "Identificação do protocolo divergente")
    require(lock["partition_unit"] == "complete_experiment", "Unidade de partição inválida")
    for name, field in zip(EXPECTED, ("split_manifest_sha256", "cv_manifest_sha256")):
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        require(actual == EXPECTED[name] == lock[field], f"SHA-256 divergente: {name}")

    main, cv = (read_csv(directory / name) for name in EXPECTED)
    require(len(main) == 34 and len({r["experiment"] for r in main}) == 34,
            "Esperados 34 experimentos únicos")
    require(Counter(r["split"] for r in main) == {"train": 27, "test": 7},
            "Esperados 27 experimentos de desenvolvimento e 7 de teste")
    require(all((r["protocol_version"], r["scenario"], r["candidate_id"]) ==
                ("SKAB_V2", "B_V2", "P01_00001") for r in main + cv),
            "Identificação dos manifestos divergente")
    for r in main:
        n = int(r["n_samples"])
        require(int(r["start_row"]) == 0 and int(r["end_row_exclusive"]) == n and n > 0,
                "Experimento incompleto")
        require(int(r["n_normal"]) + int(r["n_anomaly"]) == n, "Contagem de classes inconsistente")

    by_id = {r["experiment"]: r for r in main}
    development = {e for e, r in by_id.items() if r["split"] == "train"}
    test = {e for e, r in by_id.items() if r["split"] == "test"}
    for key, ids, expected_n in (("training", development, 29466), ("test", test, 7935)):
        require(ids == set(lock[key]["experiment_ids"]), f"Identidades divergentes: {key}")
        require(len(ids) == lock[key]["experiments"], f"Número de experimentos divergente: {key}")
        require(sum(int(by_id[e]["n_samples"]) for e in ids) == expected_n == lock[key]["observations"],
                f"Contagem de observações divergente: {key}")
    require(not development.intersection(test), "Vazamento entre desenvolvimento e teste")
    require(lock["test"]["previously_evaluated_in_V1"] is True and
            lock["test"]["external_blind_test"] is False, "Histórico de exposição divergente")
    require(lock["partition_changes_allowed"] is False and
            lock["test_based_optimization_allowed"] is False, "Protocolo não congelado")
    require(lock["cross_validation"]["folds"] == 3 and lock["cross_validation"]["seed"] == 42,
            "Configuração CV divergente")

    require(len(cv) == 81 and {r["fold"] for r in cv} == {"1", "2", "3"},
            "Esperadas 81 associações em 3 folds")
    require(len({(r["fold"], r["experiment"]) for r in cv}) == 81,
            "Associação fold/experimento duplicada")
    seen = Counter()
    for fold in ("1", "2", "3"):
        rows = [r for r in cv if r["fold"] == fold]
        require(all(r["experiment"] in development and r["split"] == "train" for r in rows),
                f"Experimento de teste ou fora do desenvolvimento no fold {fold}")
        require(Counter(r["cv_split"] for r in rows) == {"train": 18, "validation": 9},
                f"Fold {fold}: esperados 18 treino e 9 validação")
        require({r["experiment"] for r in rows} == development, f"Cobertura incompleta no fold {fold}")
        require(all(all(r[k] == by_id[r["experiment"]][k] for k in by_id[r["experiment"]])
                    for r in rows), f"Metadados divergentes no fold {fold}")
        validation = {r["experiment"] for r in rows if r["cv_split"] == "validation"}
        require(validation == set(lock["cross_validation"]["validation_experiment_ids"][fold]),
                f"Validação divergente do lock no fold {fold}")
        seen.update(validation)
        print(f"Fold {fold}: 18 treino / 9 validação; nenhum experimento de teste")

    require(seen == Counter({e: 1 for e in development}), "Validação OOF não cobre uma vez cada experimento")
    print("OK: protocolo SKAB V2/B_V2 íntegro (27 desenvolvimento, 7 teste).")
    print("Aviso: o teste reservado já foi avaliado na V1; não é um teste externo cego.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Pasta local dos três arquivos autorizados")
    args = parser.parse_args()
    try:
        audit(args.directory)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"FALHA: {exc}\n")


if __name__ == "__main__":
    main()
