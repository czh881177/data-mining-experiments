@echo off
rem 用法: run_bench.cmd <stage>    stage = cls / reg / clu / full / all
"C:\Users\ASUS\miniconda3\envs\np_openblas\python.exe" "D:\code\KDD\arxiv\benchmark.py" %1 > "D:\code\KDD\arxiv\stage_%1.out" 2>&1
