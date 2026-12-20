# Failure taxonomy codebook

One row per rollout video (front.mp4). Fill in by watching the video; use evidence.json for green lift height.

## *_result (per block)
- `in_box`: in the box
- `lifted`: lifted but not in the box
- `touched`: touched but not lifted
- `untouched`: not touched

## first_fail_stage (stage where the FIRST block failed)
| code | stage | how to judge |
| --- | --- | --- |
| 1 | approach / align | the gripper does not move directly above the block, or its angle is clearly wrong |
| 2 | close | in position but does not close, or closes without holding the block |
| 3 | lift | holds the block but it slips while lifting |
| 4 | transport | drops it on the way |
| 5 | place / release | above the box but does not release, or releases outside the box |
| 0 | success | all three blocks in the box |

## failure_type (pick one)
- `no_close`: never closes
- `misaligned_close`: closes off-target (pushes the block away, or catches only an edge)
- `knocked_over`: knocks the block over or flips it
- `slip`: slips after lifting
- `drop_in_transit`: drops during transport
- `no_release`: holds on and does not release
- `outside_box`: releases but the block lands outside the box
- `hesitation_timeout`: hesitates back and forth near the block until 60 s
- `other`: anything else (describe in notes)

fail_time_s: video time (s) when the failure becomes clear.
