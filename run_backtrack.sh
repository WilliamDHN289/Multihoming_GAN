# #!/bin/bash

# # Parameters
# DELTA=0.9494736046924814
# MU=1.0086347823773811
# SIGMA=1.009396154777172
# TASK_ID=1

# PYTHON_BIN=/home/dhn/.conda/envs/multihome/bin/python
# SCRIPT_PATH=/home/dhn/gig-multihoming/william_attempt/via_backtrack_attempt/BacktrackViaValues.py
# LOG_DIR=/home/dhn/gig-multihoming/william_attempt/via_backtrack_attempt_log

# # Make the log dictionary
# mkdir -p $LOG_DIR

# # Log's file name
# TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
# LOGFILE=$LOG_DIR/backtrack_task${TASK_ID}_${TIMESTAMP}.log

# nohup $PYTHON_BIN $SCRIPT_PATH $DELTA $MU $SIGMA $TASK_ID > $LOGFILE 2>&1 &
# echo "Started BacktrackViaValues.py (task_id=$TASK_ID), logging to $LOGFILE"


## Single line attempt

# nohup /home/dhn/.conda/envs/multihome/bin/python \
#     /home/dhn/gig-multihoming/william_attempt/BacktrackViaValues.py \
#     0.9494736046924814 1.0086347823773811 1.009396154777172 1 \
#     > backtrack_task.log 2>&1 &



## Single line original
# nohup /home/dhn/.conda/envs/multihome/bin/python \
#     /home/dhn/gig-multihoming/william_attempt/BacktrackViaValues.py \
#     0.921374818976072 0.987683210744325 0.9868379707731472 1 \
#     > backtrack_task.log 2>&1 &



#!/bin/bash
# Run BacktrackViaValues.py with different task IDs in background
# Logs will be stored under via_backtrack_attempt_log

PYTHON=/home/dhn/.conda/envs/multihome/bin/python
SCRIPT=/home/dhn/gig-multihoming/william_attempt/BacktrackViaValues.py
LOGDIR=/home/dhn/gig-multihoming/william_attempt/via_backtrack_attempt_log

# Attempt results
# DELTA=0.9494736046924814
# MU_COST=1.0086347823773811
# SIGMA_COST=1.009396154777172

DELTA=0.921374818976072
MU_COST=0.987683210744325
SIGMA_COST=0.9868379707731472

# Original results

for i in $(seq 1 100 11101); do
  nohup $PYTHON $SCRIPT $DELTA $MU_COST $SIGMA_COST $i \
    > ${LOGDIR}/backtrack_task${i}.log 2>&1 &
done
