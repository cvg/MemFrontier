import csv
import json
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--path",
    type=str,
    required=True,
    help="Path to the directory containing CSV files",
)
parser.add_argument(
    "--exclude-image",
    action="store_true",
    default=False,
    help="Exclude image-nav subtasks from metrics.",
)
args = parser.parse_args()


input_path = args.path.rstrip("/")

if (
    not Path(input_path, "metrics").is_dir()
    and not input_path.startswith("/")
    and not input_path.startswith("output/")
):
    input_path = "output/" + input_path
path = input_path + "/metrics"
parent = Path(path).parent


memory_lookup = {}

for result_file in Path(parent).rglob("result.json"):
    try:
        with open(result_file) as rf:
            r = json.load(rf)

        parts = result_file.parts
        scene_part = parts[len(Path(parent).parts)]
        ep_part = parts[len(Path(parent).parts) + 1]  # episode-N
        task_part = parts[len(Path(parent).parts) + 3]  # task-SI-name
        ep_idx = int(ep_part.split("-")[1])
        si_idx = int(task_part.split("-")[1])
        memory_lookup[(scene_part, ep_idx, si_idx)] = bool(r.get("memory", {}).get("used", False))
    except Exception:
        pass

# Open all CSV files in the metrics directory
full_rows = []
summary = []
all_success_rate = 0
all_avg_spl = 0
all_count = 0
all_objects = {}
all_reasons = {}
all_false_positives = {}
all_max_steps = {}
total_count = 0
task_type_stats = {}
all_reasons_by_type = {}
memory_stats = {"success": {"memory": 0, "no_memory": 0}, "failure": {"memory": 0, "no_memory": 0}}

for csv_file in Path(path).glob("*.csv"):
    with open(csv_file, mode="r") as f:
        scene = csv_file.stem

        if scene[0] == "_":
            continue

        reader = csv.DictReader(f)
        is_goat = "subtask" in (reader.fieldnames or [])

        success_rate = 0
        avg_spl = 0
        count = 0
        objects = {}
        reasons = {}
        false_positives = {}
        max_steps = {}

        for row in reader:
            if args.exclude_image and row.get("type") == "image":
                continue

            success = float(row["success"])
            spl = float(row["spl"])
            object_goal = row.get("target") or row.get("object_goal", "")
            reason = row.get("termination_reason", "")
            dtg = row.get("distance_to_goal", "")

            entry = {"scene": scene, **row}
            full_rows.append(entry)

            success_rate += success
            avg_spl += spl
            count += 1

            task_type = row.get("type", "object") or "object"
            if task_type not in task_type_stats:
                task_type_stats[task_type] = {"success": 0, "spl": 0, "count": 0}

            task_type_stats[task_type]["success"] += success
            task_type_stats[task_type]["spl"] += spl
            task_type_stats[task_type]["count"] += 1

            if object_goal not in objects:
                objects[object_goal] = {"success": 0, "count": 0}

            objects[object_goal]["count"] += 1
            objects[object_goal]["success"] += success

            total_count += 1

            ep_idx = int(row.get("episode") or -1)
            si_idx = int(row.get("subtask") or -1)
            mem_col = (row.get("memory_used") or "").strip().lower()

            if mem_col:
                used_memory = mem_col in ("true", "1", "yes")
            else:
                used_memory = memory_lookup.get((scene, ep_idx, si_idx), False)

            outcome = "success" if success >= 1 else "failure"
            memory_stats[outcome]["memory" if used_memory else "no_memory"] += 1

            if success < 1 and reason:
                if reason not in reasons:
                    reasons[reason] = 0

                reasons[reason] += 1
                if task_type not in all_reasons_by_type:
                    all_reasons_by_type[task_type] = {}

                all_reasons_by_type[task_type][reason] = all_reasons_by_type[task_type].get(reason, 0) + 1

        if count == 0:
            continue

        success_rate /= count
        avg_spl /= count

        for obj, vals in objects.items():
            if obj not in all_objects:
                all_objects[obj] = {"success": 0, "count": 0}

            all_objects[obj]["success"] += vals["success"]
            all_objects[obj]["count"] += vals["count"]

        for reason, val in reasons.items():
            if reason not in all_reasons:
                all_reasons[reason] = 0

            all_reasons[reason] += val


        # mean over all subtasks
        all_success_rate += success_rate * count
        all_avg_spl += avg_spl * count
        all_count += count

        print(
            f"Scene: {scene}, Success Rate: {success_rate:.4f}, Average SPL: {avg_spl:.4f}, Count: {count}"
        )
        summary.append([scene, f"{success_rate:.4f}", f"{avg_spl:.4f}", str(count)])


# Print per-object success rates
object_success_rates = []
for obj, vals in all_objects.items():
    obj_success_rate = vals["success"] / vals["count"]
    object_success_rates.append((obj, obj_success_rate, vals["count"]))
    print(f"Object: {obj}, Success Rate: {obj_success_rate:.4f} ({vals['count']} episodes)")

# Print failure reasons
reason_rates = []
for reason, val in all_reasons.items():
    reason_rates.append((reason, val))

# All rows of all scenes in one CSV
if full_rows:
    fieldnames = list(dict.fromkeys(k for row in full_rows for k in row.keys()))
    
    with open(str(parent) + "/full_metrics.csv", mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(full_rows)

# Write summary CSV file
with open(str(parent) + "/summary_metrics.csv", mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["scene", "success_rate", "average_spl", "count"])
    writer.writerows(summary)

    writer.writerow([])
    writer.writerow(["object_goal", "success_rate", "count"])
    for obj, rate, cnt in sorted(object_success_rates):
        writer.writerow([obj, f"{rate:.4f}", cnt])

    overall_sr = all_success_rate / all_count if all_count else 0
    overall_spl = all_avg_spl / all_count if all_count else 0
    writer.writerow([])
    writer.writerow(["Overall", f"{overall_sr:.4f}", f"{overall_spl:.4f}", total_count])

    print(f"Overall SR: {overall_sr:.4f}, SPL: {overall_spl:.4f}, Total: {total_count}")

    writer.writerow([])
    writer.writerow(["task_type", "success_rate", "avg_spl", "count"])
    for task_type, stats in sorted(task_type_stats.items()):
        t_sr = stats["success"] / stats["count"] if stats["count"] else 0
        t_spl = stats["spl"] / stats["count"] if stats["count"] else 0
        writer.writerow([task_type, f"{t_sr:.4f}", f"{t_spl:.4f}", stats["count"]])
        print(f"Task Type: {task_type}, SR: {t_sr:.4f}, SPL: {t_spl:.4f}, Count: {stats['count']}")

    writer.writerow([])
    writer.writerow(["failure_reason", "count"])
    for reason, count in sorted(reason_rates):
        writer.writerow([reason, count])

    for task_type in sorted(all_reasons_by_type.keys()):
        writer.writerow([])
        writer.writerow([f"failure_reason ({task_type})", "count"])
        for reason, count in sorted(all_reasons_by_type[task_type].items()):
            writer.writerow([reason, count])

    writer.writerow([])
    writer.writerow(["outcome", "memory_used", "count"])
    for outcome in ["success", "failure"]:
        for mem_key in ["memory", "no_memory"]:
            cnt = memory_stats[outcome][mem_key]
            writer.writerow([outcome, mem_key, cnt])
            print(f"{outcome} + {mem_key}: {cnt}")


