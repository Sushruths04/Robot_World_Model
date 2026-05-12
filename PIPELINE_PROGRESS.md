# Agent Pipeline Progress Summary

**Date:** Tue May 5 2026  
**Working Directory:** `/teamspace/studios/this_studio/`

---

## Completed Adapters (4 Trained)

| Task | Status | checkpoint |
|------|--------|------------|
| turn_on_the_light_switch | ✅ DONE | `lora_adapters/turn_on_the_light_switch/best_adapter.pt` |
| arrange_flowers | ✅ DONE | `lora_adapters/arrange_flowers/best_adapter.pt` |
| shred_paper | ✅ DONE | `lora_adapters/shred_paper/best_adapter.pt` |
| wipe_the_blackboard | ✅ DONE | `lora_adapters/wipe_the_blackboard/best_adapter.pt` |

---

## Skipped/Failed Tasks

| Task | Reason |
|------|--------|
| arrange_fruits | Download incomplete (split tar issue) |
| fold_the_clothes | Download incomplete (split tar issue) |

---

## Remaining Tasks (27 Left)

```
arrange_fruits
fold_the_clothes
hang_the_cup
hold_the_tray_with_both_hands
item_classification
lint_roller_remove_dirt
pack_the_items
pack_the_toothbrush_holder
paint_jam
pick_out_the_green_blocks
place_objects_into_desk_drawer
press_the_button
put_in_pen_container
put_the_books_back
put_the_pencil_case_into_the_schoolbag
put_the_shoes_back
scoop_with_a_small_spoon
stack_bowls
stamp_positioning
sweep_the_trash
tidy_up_the_makeup_table
tie_a_knot
untie_the_shoelaces
water_the_flowers
wipe_the_table
wrap_with_a_soft_cloth
```

---

## Session History

| Time | Event |
|------|-------|
| 16:35 | Phase0 environment setup |
| 16:37 | Spirit base present, task list loaded |
| 16:37 | World model copied, scripts created |
| 16:37 | First adapter trained (open_the_drawer) |
| 16:48 | Started running 29 more adapters |
| 17:05 | Resume check |
| 17:07 | Fetched task list from Table30v2 |
| 17:10 | turn_on_the_light_switch adapter done |
| 17:15 | arrange_flowers download timeout |
| 18:08 | Resume with 6hr timeout |
| 18:24 | arrange_flowers downloaded & trained |
| 18:42 | arrange_fruits skipped (incomplete) |
| 18:47 | Resume - cleaning and training more |
| 18:49 | arrange_fruits skipped |
| 18:51 | fold_the_clothes skipped |
| 18:54 | shred_paper trained |
| 18:58 | wipe_the_blackboard trained |

---

## Current State

- **4 adapters** successfully trained and saved
- **2 tasks** skipped due to download issues (need retry)
- **27 tasks** remaining to download and train
- Pipeline can be resumed from current point

---

## How to Resume

Run the download script to continue:
```bash
python /teamspace/studios/this_studio/robot_world_model/scripts/download_task.py
```
Or run all tasks:
```bash
bash /teamspace/studios/this_studio/robot_world_model/scripts/run_all_tasks.sh
```