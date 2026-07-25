#!/bin/bash

mkdir -p data/HalfCorrect
mkdir -p logs/HalfCorrect

for p in 0.7 0.8 0.9
do
    mkdir -p "logs/HalfCorrect/p_correct_${p}"

    for n in $(seq 1000 1000 12000)
    do
        half=$((n/2))

        mkdir -p "data/HalfCorrect/p_correct_${p}/Inequalities_${n}"

        echo "=================================="
        echo "p=$p  Inequalities=$n"
        echo "=================================="

        for run in $(seq 0 9)
        do
            echo "Run $run"

            python3 recover_hbp.py \
                --save-path "data/HalfCorrect/p_correct_${p}/Inequalities_${n}" \
                --save-dir "run_${run}" \
                new \
                --max-delta-v 10 \
                --p-correct $p \
                --certain-correct $half \
                $n \
                > "logs/HalfCorrect/p_correct_${p}/Inequalities_${n}_run_${run}.log" 2>&1
        done
    done
done
