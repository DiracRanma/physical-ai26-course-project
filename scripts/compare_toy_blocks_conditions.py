"""Aggregate only exact realized start matches between two rollout JSONL files."""
import argparse
import collections
import json
from pathlib import Path

OBJECTS = {"green_block", "blue_block", "red_block"}
OPTIONAL_ORIENTATION = ("object_quaternion_wxyz", "object_world_yaw_offset_deg")


def read_rollout(path):
    header = None
    rows = {}
    with path.open() as f:
        for line in f:
            entry = json.loads(line)
            if entry["type"] == "header":
                if header is not None:
                    raise ValueError(f"{path.name}: multiple headers")
                header = entry
            if entry["type"] != "episode":
                continue
            i = entry["episode"]
            if i in rows or entry["status"] not in ("succeeded", "failed"):
                raise ValueError(f"{path.name}: duplicate or non-terminal episode {i}")
            factors = entry["factors"]
            if set(factors["object_position"]) != OBJECTS or "rect_light" not in factors["lighting"]:
                raise ValueError(f"{path.name}: missing Toy Blocks position or lighting factors")
            chosen = {k: factors[k] for k in ("object_position", "lighting")}
            if header and header.get("official_leaderboard") is False:
                if not all(set(factors.get(k, {})) == OBJECTS for k in OPTIONAL_ORIENTATION):
                    raise ValueError(f"{path.name}: stress episode {i} lacks the three measured orientations")
            for k in OPTIONAL_ORIENTATION:
                if k in factors:
                    chosen[k] = factors[k]
            rows[i] = (
                json.dumps(chosen, sort_keys=True, separators=(",", ":"), allow_nan=False),
                entry["status"], entry.get("instruction"),
            )
    if header is None or not rows or sorted(rows) != list(range(len(rows))):
        raise ValueError(f"{path.name}: missing header or episodes are not complete and indexed from zero")
    return header, rows


def summarize(left, right):
    lh, a = read_rollout(left)
    rh, b = read_rollout(right)
    for key in ("eval_sha256", "num_envs", "episode_length_s", "official_leaderboard"):
        if lh.get(key) != rh.get(key):
            raise ValueError(f"Incompatible evaluation setting: {key}")
    if not lh.get("eval_sha256"):
        raise ValueError("Missing evaluator hash")
    ca = collections.Counter(row[0] for row in a.values())
    cb = collections.Counter(row[0] for row in b.values())
    exact_pairs = [i for i in a.keys() & b.keys() if a[i][0] == b[i][0]]
    instruction_pairs = [i for i in exact_pairs if a[i][2] == b[i][2]]
    return {
        "left": {"episodes": len(a), "successes": sum(x[1] == "succeeded" for x in a.values()), "duplicate_conditions": len(a) - len(ca)},
        "right": {"episodes": len(b), "successes": sum(x[1] == "succeeded" for x in b.values()), "duplicate_conditions": len(b) - len(cb)},
        "left_seed": lh.get("seed"),
        "right_seed": rh.get("seed"),
        "exact_realized_condition_matches_at_same_episode_index": len(exact_pairs),
        "exact_condition_and_instruction_matches_at_same_episode_index": len(instruction_pairs),
        "exact_condition_multiset_overlap_ignoring_episode_index": sum((ca & cb).values()),
        "left_only_successes_on_exact_condition_and_instruction_pairs": sum(a[i][1] == "succeeded" and b[i][1] == "failed" for i in instruction_pairs),
        "right_only_successes_on_exact_condition_and_instruction_pairs": sum(b[i][1] == "succeeded" and a[i][1] == "failed" for i in instruction_pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.left, args.right), indent=2))


if __name__ == "__main__":
    main()
