import os
import numpy as np
import pandas as pd
from scipy import stats
from collections import Counter, defaultdict

from constants import *
from disk_utils import load_json
from dataset import load_pieces, read_split_files, komma_index
from stat_utils import friedman_test
from dataset import get_duration_values
from sklearn.metrics import accuracy_score
from baselines import get_split, build_features, get_classifier_grid
from faithfulness import (
    DELETION_FRACTIONS,
    NUM_RANDOM_DRAWS,
    delete_notes,
    other_occurrences_order
)

# Smaller checks that are reported in the paper and are computed from the
# stored result files (no trained network is needed).

EARLIER_TRAININGS_DIR = os.path.join(RESULTS_DIR, "earlier_trainings")


# ---------------------------------------------------------------------------
# Pieces with the same opening
# ---------------------------------------------------------------------------
def find_same_opening_groups(pieces, num_pitched_notes=30):
    """
    Groups of pieces whose first num_pitched_notes pitched notes (rests left
    out) have the same pitches. Most of them are an instrumental interlude
    (aranagme) that SymbTr holds as a file of its own and also at the
    beginning of a song.

    returns List[List[int]]: piece indices of every group with 2+ pieces
    """
    pieces_by_opening = defaultdict(list)

    for i, piece in enumerate(pieces):
        pitches = []
        for note in piece["notes"]:
            if note[0] == REST_ID:
                continue
            pitches.append(komma_index(note[0], note[1], note[2]))

        opening = tuple(pitches[:num_pitched_notes])
        pieces_by_opening[opening].append(i)

    groups = []
    for piece_indices in pieces_by_opening.values():
        if len(piece_indices) > 1:
            groups.append(piece_indices)

    return groups


def near_duplicate_check(
    tags,
    seeds=SEEDS,
    num_pitched_notes=30,
    results_dir=RESULTS_DIR,
    split_dir=SPLIT_DIR
):
    """
    How many test classifications concern a piece that has a piece with the
    same opening in the training subset of the same split, and what is the
    accuracy without them?

    returns a DataFrame with one row per tag
    """
    pieces, _, _ = load_pieces()
    groups = find_same_opening_groups(pieces, num_pitched_notes)

    rows = []
    for tag in tags:
        num_affected = 0
        num_affected_correct = 0
        num_other = 0
        num_other_correct = 0

        for seed in seeds:
            train_idx, _, _ = read_split_files(pieces, seed, split_dir)
            train_idx = set(train_idx)

            # pieces that have a group member in the training subset
            affected_f_names = set()
            for group in groups:
                for i in group:
                    for j in group:
                        if j != i and j in train_idx:
                            affected_f_names.add(pieces[i]["f_name"])

            result = load_json(
                os.path.join(results_dir, tag, f"seed{seed}.json"))

            for f_name, label, pred in zip(
                    result["test_files"],
                    result["test_labels"],
                    result["test_preds"]):
                if f_name in affected_f_names:
                    num_affected += 1
                    num_affected_correct += int(label == pred)
                else:
                    num_other += 1
                    num_other_correct += int(label == pred)

        num_all = num_affected + num_other
        num_correct = num_affected_correct + num_other_correct

        rows.append({
            "tag": tag,
            "n_groups": len(groups),
            "n_affected": num_affected,
            "accuracy_all": 100 * num_correct / num_all,
            "accuracy_without_affected": 100 * num_other_correct / num_other
        })

    return pd.DataFrame(rows)


def count_test_occurrences(seeds=SEEDS, split_dir=SPLIT_DIR):
    """
    In how many splits is a piece in the test subset?
    returns {number of splits: number of pieces}
    """
    pieces, _, _ = load_pieces()

    num_splits_by_piece = Counter()
    for seed in seeds:
        _, _, test_idx = read_split_files(pieces, seed, split_dir)
        for i in test_idx:
            num_splits_by_piece[i] += 1

    return dict(sorted(Counter(num_splits_by_piece.values()).items()))


# ---------------------------------------------------------------------------
# Predictions for transposed test pieces
# ---------------------------------------------------------------------------
def transposition_predictions(
    tag,
    kommas,
    seeds=SEEDS,
    results_dir=RESULTS_DIR
):
    """
    Predictions of a model for the test pieces transposed by `kommas`,
    pooled over the splits.

    returns a DataFrame: rows = true makam, columns = predicted makam, counts
    """
    labels = []
    preds = []

    for seed in seeds:
        result = load_json(os.path.join(
            results_dir, tag, f"seed{seed}__transpose{kommas:+d}.json"))
        labels.extend(result["test_labels"])
        preds.extend(result["test_preds"])

    table = pd.crosstab(
        pd.Series([MAKAM_NAMES[i] for i in labels], name="true"),
        pd.Series([MAKAM_NAMES[i] for i in preds], name="predicted")
    )

    return table


def prediction_shares(prediction_table):
    """
    Share of all predictions that every makam receives, largest first.
    A few makams with almost all predictions = the model has collapsed.
    """
    counts = prediction_table.sum(axis=0).sort_values(ascending=False)
    return counts / counts.sum()


# ---------------------------------------------------------------------------
# Pitch enrichment in earlier trainings
# ---------------------------------------------------------------------------
def compare_with_earlier_trainings(enrichment, min_occ_share=0.05):
    """
    Are the pitch findings the same in the two earlier trainings of the
    same model (other software environments)?

    For the pitches with at least min_occ_share of the notes of their makam:
    Spearman rank correlation of the enrichment values of the present
    training with those of each earlier training.

    enrichment: the pitch enrichment table of the present training
    returns a DataFrame with one row per earlier training
    """
    current = enrichment.set_index(["makam", "pitch"])
    current = current[current["occ_share"] >= min_occ_share]

    rows = []
    for name in ["prelim", "first_deterministic"]:
        earlier = pd.read_csv(os.path.join(
            EARLIER_TRAININGS_DIR, f"{name}_pitch_enrichment.csv"))
        earlier = earlier.set_index(["makam", "pitch"])

        both = current.join(
            earlier[["enrichment", "attn_share"]],
            rsuffix="_earlier",
            how="inner"
        )

        report = load_json(os.path.join(
            EARLIER_TRAININGS_DIR, f"{name}_report.json"))
        duration = report["duration_all"]

        rows.append({
            "training": name,
            "n_pitches": len(both),
            "spearman_enrichment": stats.spearmanr(
                both["enrichment"], both["enrichment_earlier"]).correlation,
            "max_attn_share_difference": float(
                (both["attn_share"] - both["attn_share_earlier"]).abs().max()),
            "duration_kendall_W_five_bins": duration["kendall_W"],
            "duration_friedman_p_five_bins": duration["friedman_p"]
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# How general and how stable is the enrichment of the altered degrees?
# ---------------------------------------------------------------------------
def altered_degree_counts(enrichment, min_occ_share=0.05):
    """
    How many of the pitches that carry an accidental are attended above
    their frequency?

    Only the pitches with at least min_occ_share of the notes of their
    makam are counted.

    enrichment: the pitch enrichment table (AttentionInspector)
    returns a dict with the number of such pitches, how many of them have
    an enrichment of 2 or more, between 1 and 2, and below 1
    """
    frequent = enrichment[enrichment["occ_share"] >= min_occ_share]
    altered = frequent[frequent["pitch"].str.contains("#")]
    values = altered["enrichment"]

    return {
        "n_altered_pitches": int(len(altered)),
        "enrichment_2_or_more": int((values >= 2).sum()),
        "enrichment_1_to_2": int(((values >= 1) & (values < 2)).sum()),
        "enrichment_below_1": int((values < 1).sum())
    }


def enrichment_between_splits(inspector, note_table, min_occ_share=0.05):
    """
    The enrichment values of the paper are pooled over the five splits.
    Here they are computed for every split on its own (its model and its
    test pieces), to see how much they vary.

    inspector:  AttentionInspector (for its pitch_enrichment function)
    note_table: note table of all splits
    returns
        per_split: DataFrame, one row per makam and pitch with at least
                   min_occ_share of the notes of the makam (pooled), with
                   the pooled enrichment and the enrichment in every split
        summary:   dict with the range of the pairwise Spearman rank
                   correlations between splits and the makams whose most
                   attended pitch is the same in all splits
    """
    pooled = inspector.pitch_enrichment(note_table)
    pooled = pooled.set_index(["makam", "pitch"])
    frequent = pooled[pooled["occ_share"] >= min_occ_share]

    per_split = frequent[["pitch_aeu", "enrichment"]].copy()
    per_split = per_split.rename(columns={"enrichment": "pooled"})

    seeds = sorted(note_table["seed"].unique())
    top_pitches = {}

    for seed in seeds:
        split_notes = note_table[note_table["seed"] == seed]
        split_table = inspector.pitch_enrichment(split_notes)
        split_table = split_table.set_index(["makam", "pitch"])

        per_split[f"split_{seed}"] = split_table["enrichment"].reindex(
            per_split.index)

        # most attended pitch of every makam in this split
        top_index = split_table.groupby(level="makam")["attn_share"].idxmax()
        for makam, pitch in top_index.values:
            top_pitches.setdefault(makam, []).append(pitch)

    split_columns = [f"split_{seed}" for seed in seeds]
    per_split["min"] = per_split[split_columns].min(axis=1)
    per_split["max"] = per_split[split_columns].max(axis=1)

    correlations = []
    for i in range(len(split_columns)):
        for j in range(i + 1, len(split_columns)):
            both = per_split[[split_columns[i], split_columns[j]]].dropna()
            correlations.append(stats.spearmanr(
                both.iloc[:, 0], both.iloc[:, 1]).correlation)

    same_top_pitch = sorted(
        makam for makam, pitches in top_pitches.items()
        if len(set(pitches)) == 1)

    summary = {
        "n_pitches": int(len(per_split)),
        "spearman_min": float(np.min(correlations)),
        "spearman_max": float(np.max(correlations)),
        "spearman_mean": float(np.mean(correlations)),
        "makams_with_same_top_pitch_in_all_splits": same_top_pitch
    }

    return per_split.reset_index(), summary


# ---------------------------------------------------------------------------
# Permutation null for the Friedman tests on per-unit attention values
# ---------------------------------------------------------------------------
def unit_by_bin(note_table, bin_column, statistic):
    """
    One row per unit (test classification), one column per bin.

    statistic: "mean" or "median" of the length-normalised attention of
               the notes of the bin, or "high_share" (share of the notes
               of the bin that are high-attention notes)
    """
    unit_key = ["seed", "f_name"]

    if statistic == "high_share":
        grouped = note_table.groupby(unit_key + [bin_column])["high"].mean()
    elif statistic == "median":
        grouped = note_table.groupby(
            unit_key + [bin_column])["norm_attn"].median()
    else:
        grouped = note_table.groupby(
            unit_key + [bin_column])["norm_attn"].mean()

    return grouped.unstack(bin_column)


def friedman_permutation_test(
    note_table,
    bin_column,
    statistic="mean",
    num_permutations=200,
    seed=0
):
    """
    Friedman test across the bins of bin_column ("dur_bin" or "meas_pos")
    on a per-unit statistic, with a permutation null.

    Small bins can produce a Kendall's W above 0 without any relation
    between the bin and attention. To see how much, the attention values
    (and high-attention flags) are shuffled among the notes of every unit
    and W is computed again; this is repeated num_permutations times.
    Only the units that contain every bin are used.

    note_table: note table (leave the rests out for the duration bins)
    returns a dict with the number of units, the mean of the per-unit
    statistic per bin, chi2, p and W of the Friedman test, the mean and
    the maximum of W after shuffling, and the permutation p-value
    """
    columns = ["seed", "f_name", bin_column, "norm_attn", "high"]
    notes = note_table[columns].copy()

    observed_table = unit_by_bin(notes, bin_column, statistic).dropna()
    chi2, p_value, observed_w = friedman_test(observed_table)

    # keep only the notes of the units that contain every bin
    complete_units = set(observed_table.index)
    unit_index = pd.MultiIndex.from_frame(notes[["seed", "f_name"]])
    notes = notes[unit_index.isin(complete_units)].reset_index(drop=True)

    rows_by_unit = notes.groupby(["seed", "f_name"]).indices
    original_attn = notes["norm_attn"].values.copy()
    original_high = notes["high"].values.copy()

    rng = np.random.RandomState(seed)
    shuffled_w_values = []

    for _ in range(num_permutations):
        shuffled_attn = original_attn.copy()
        shuffled_high = original_high.copy()

        for unit_rows in rows_by_unit.values():
            order = rng.permutation(len(unit_rows))
            shuffled_attn[unit_rows] = original_attn[unit_rows][order]
            shuffled_high[unit_rows] = original_high[unit_rows][order]

        notes["norm_attn"] = shuffled_attn
        notes["high"] = shuffled_high

        shuffled_table = unit_by_bin(notes, bin_column, statistic).dropna()
        _, _, shuffled_w = friedman_test(shuffled_table)
        shuffled_w_values.append(shuffled_w)

    shuffled_w_values = np.array(shuffled_w_values)
    num_as_large = int((shuffled_w_values >= observed_w).sum())

    return {
        "bin_column": bin_column,
        "statistic": statistic,
        "n_units": int(len(observed_table)),
        "mean_by_bin": observed_table.mean().to_dict(),
        "friedman_chi2": chi2,
        "friedman_p": p_value,
        "kendall_W": observed_w,
        "shuffled_W_mean": float(shuffled_w_values.mean()),
        "shuffled_W_max": float(shuffled_w_values.max()),
        "num_permutations": num_permutations,
        "permutation_p": (num_as_large + 1) / (num_permutations + 1)
    }


# ---------------------------------------------------------------------------
# Is the last note of a piece its tonic?
# ---------------------------------------------------------------------------
def final_note_agreement(pieces, labels):
    """
    The baseline hist53_final_dur takes the last pitched note of a piece as
    its reference. How uniform is that note within a makam?

    returns a DataFrame with one row per makam: the number of pieces, the
    most common pitch class (0-52, kommas above C) of the last note and the
    number of pieces that end on it
    """
    final_classes = defaultdict(list)

    for piece, label in zip(pieces, labels):
        final_class = None
        for note in piece["notes"]:
            komma = komma_index(note[0], note[1], note[2])
            if komma is not None:
                final_class = komma % KOMMAS_PER_OCTAVE
        final_classes[MAKAM_NAMES[label]].append(final_class)

    rows = []
    for makam, classes in final_classes.items():
        most_common_class, count = Counter(classes).most_common(1)[0]
        rows.append({
            "makam": makam,
            "n_pieces": len(classes),
            "most_common_final_class": most_common_class,
            "n_ending_on_it": count
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# What the deletion of the most attended notes does to the pitch content
# ---------------------------------------------------------------------------
def attention_orders_from_note_table(note_table):
    """
    The attention order of every unit (seed, piece): note indices, the most
    attended note first, from the stored note table.

    returns {(seed, f_name): array of note indices}
    """
    orders = {}
    for (seed, f_name), unit_notes in note_table.groupby(["seed", "f_name"]):
        alpha = unit_notes.sort_values("t")["alpha"].values
        orders[(seed, f_name)] = np.argsort(-alpha)

    return orders


def pitch_depletion_by_attention(note_table, pieces, fractions=DELETION_FRACTIONS):
    """
    How much of a pitch does the deletion of the most attended notes remove?

    For every unit and every fraction of deleted notes:
    - all_other_available: every pitch has at least as many other notes as
      most attended notes, so that the control "other occurrences" can
      delete the same pitches without filling up
    - removes_a_pitch: the deletion removes every note of at least one pitch
    - main_pitch_removed: share of the notes of the pitch with the most
      deleted notes that is deleted

    A pitch is note letter, accidental and octave.

    returns a DataFrame with one row per fraction (means over the units)
    """
    piece_by_f_name = {piece["f_name"]: piece for piece in pieces}
    orders = attention_orders_from_note_table(note_table)

    rows = []
    for fraction in fractions:
        all_other_available = []
        removes_a_pitch = []
        main_pitch_removed = []

        for (seed, f_name), order in orders.items():
            notes = piece_by_f_name[f_name]["notes"]
            T = len(notes)
            num_delete = min(int(round(fraction * T)), T - 1)

            deleted_by_pitch = Counter(
                notes[t][:3] for t in order[:num_delete])
            all_by_pitch = Counter(note[:3] for note in notes)

            all_other_available.append(all(
                all_by_pitch[pitch] - count >= count
                for pitch, count in deleted_by_pitch.items()))
            removes_a_pitch.append(any(
                all_by_pitch[pitch] == count
                for pitch, count in deleted_by_pitch.items()))

            main_pitch, main_count = deleted_by_pitch.most_common(1)[0]
            main_pitch_removed.append(main_count / all_by_pitch[main_pitch])

        rows.append({
            "frac": fraction,
            "n_units": len(orders),
            "all_other_available": float(np.mean(all_other_available)),
            "removes_a_pitch": float(np.mean(removes_a_pitch)),
            "main_pitch_removed": float(np.mean(main_pitch_removed))
        })

    return pd.DataFrame(rows)


def histogram_deletion_check(
    note_table,
    feature_kind="hist53_cnt",
    classifier_name="logreg",
    seeds=SEEDS,
    fractions=DELETION_FRACTIONS,
    num_random_draws=NUM_RANDOM_DRAWS,
    split_dir=SPLIT_DIR
):
    """
    The deletion tests of the attention model, applied to a pitch-histogram
    classifier.

    A classifier on pitch counts cannot tell one note of a pitch from
    another. If deleting the notes that the ATTENTION MODEL attends most
    hurts this classifier more than deleting other notes of the same
    pitches (control "other occurrences") or random notes, the difference
    comes from the pitch content that is removed, not from the particular
    notes.

    The classifier is trained as in baselines.run_baseline (setting chosen
    on the validation subset). The attention order of every test piece is
    taken from the stored note table of the attention model.

    returns a DataFrame: accuracy per seed, fraction and deletion order
    (attn_top, other_occurrences, random; the last two averaged over
    num_random_draws draws)
    """
    pieces, labels, vocab = load_pieces()
    dur_values = get_duration_values(vocab)
    y = np.asarray(labels)
    orders = attention_orders_from_note_table(note_table)

    rows = []
    for seed in seeds:
        train_idx, val_idx, test_idx = get_split(pieces, labels, seed, split_dir)

        X_train = build_features(pieces, train_idx, dur_values, feature_kind)
        X_val = build_features(pieces, val_idx, dur_values, feature_kind)

        best_val_acc = None
        best_classifier = None
        for _, _, classifier in get_classifier_grid(classifier_name):
            classifier.fit(X_train, y[train_idx])
            val_acc = accuracy_score(y[val_idx], classifier.predict(X_val))
            if best_val_acc is None or val_acc > best_val_acc:
                best_val_acc = val_acc
                best_classifier = classifier

        test_pieces = [pieces[i] for i in test_idx]
        y_test = y[test_idx]

        def accuracy_of(shortened_pieces):
            X = build_features(
                shortened_pieces, range(len(shortened_pieces)),
                dur_values, feature_kind)
            return accuracy_score(y_test, best_classifier.predict(X))

        base_accuracy = accuracy_of(test_pieces)
        rng = np.random.RandomState(seed)

        for fraction in fractions:
            attention_orders = [
                orders[(seed, piece["f_name"])] for piece in test_pieces]

            accuracies = {"attn_top": [], "other_occurrences": [], "random": []}

            accuracies["attn_top"].append(accuracy_of([
                delete_notes(piece, order, fraction)
                for piece, order in zip(test_pieces, attention_orders)]))

            for _ in range(num_random_draws):
                accuracies["other_occurrences"].append(accuracy_of([
                    delete_notes(
                        piece,
                        other_occurrences_order(piece, order, fraction, rng)[0],
                        fraction)
                    for piece, order in zip(test_pieces, attention_orders)]))
                accuracies["random"].append(accuracy_of([
                    delete_notes(piece, None, fraction, rng)
                    for piece in test_pieces]))

            for order_name, values in accuracies.items():
                rows.append({
                    "seed": seed,
                    "order": order_name,
                    "frac": fraction,
                    "accuracy": float(np.mean(values)),
                    "base_accuracy": base_accuracy
                })

    return pd.DataFrame(rows)
