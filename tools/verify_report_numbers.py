#!/usr/bin/env python3
"""从 results/ 重算 REPORT.md 与 docs/08-analysis.md 里的每一个数字。

只用标准库，不需要 torch / GPU / 数据集 —— 目的是让任何人 clone 之后
一条命令就能验证"报告里的数是否真的来自这些结果文件"。

用法:
    python tools/verify_report_numbers.py            # 打印 期望 vs 实算
    python tools/verify_report_numbers.py --strict   # 有偏差时以非零码退出
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), 'results')


def load_rewards(name):
    """从 eval_log.json 里取出 50 个测试回合的 reward，按种子排序。"""
    path = os.path.join(RES, name)
    with open(path) as f:
        d = json.load(f)
    pairs = [(int(k.split('_')[-1]), v) for k, v in d.items()
             if k.startswith('test/sim_max_reward_')]
    pairs.sort()
    return [v for _, v in pairs]


def mean(xs):
    return sum(xs) / len(xs)


def stdev(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def sem(xs):
    return stdev(xs) / math.sqrt(len(xs))


def corr(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float('nan')


def paired_t(a, b):
    """a - b 的配对 t 值。"""
    d = [x - y for x, y in zip(a, b)]
    return mean(d) / (stdev(d) / math.sqrt(len(d)))


class Checker:
    def __init__(self, strict):
        self.rows = []
        self.bad = 0
        self.strict = strict

    def check(self, label, expected, actual, tol=1e-4):
        ok = abs(expected - actual) <= tol
        if not ok:
            self.bad += 1
        self.rows.append((ok, label, expected, actual, tol))

    def check_int(self, label, expected, actual):
        ok = expected == actual
        if not ok:
            self.bad += 1
        self.rows.append((ok, label, expected, actual, 0))

    def report(self):
        w = max(len(r[1]) for r in self.rows)
        print(f'{"":2} {"指标".ljust(w)}  {"报告值":>10}  {"实算值":>10}')
        print('-' * (w + 30))
        for ok, label, exp, act, tol in self.rows:
            mark = 'OK' if ok else '>>'
            if isinstance(exp, int):
                print(f'{mark} {label.ljust(w)}  {exp:>10d}  {act:>10d}')
            else:
                print(f'{mark} {label.ljust(w)}  {exp:>10.4f}  {act:>10.4f}')
        print('-' * (w + 30))
        print(f'{len(self.rows) - self.bad}/{len(self.rows)} 项一致')
        return self.bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--strict', action='store_true')
    a = ap.parse_args()
    c = Checker(a.strict)

    a300 = load_rewards('eval_log_ours_epoch300.json')
    a500 = load_rewards('eval_log_ours_epoch500.json')
    off = load_rewards('eval_log_official_gpu_backend.json')
    for nm, v in [('epoch300', a300), ('epoch500', a500), ('official', off)]:
        if len(v) != 50:
            raise SystemExit(f'{nm} 应该 50 个回合，实际 {len(v)}')

    # ---- 三个模型的均值与标准误（REPORT §7.2 / §8.1）----
    c.check('epoch300 mean_score', 0.9721, mean(a300), 5e-5)
    c.check('epoch300 标准误', 0.0134, sem(a300), 5e-5)
    c.check('epoch500 mean_score', 0.9382, mean(a500), 5e-5)
    c.check('epoch500 标准误', 0.0326, sem(a500), 5e-5)
    c.check('official mean_score', 0.9155, mean(off), 5e-5)
    c.check('official 标准误', 0.0347, sem(off), 5e-5)

    # ---- 恰好满分与完全失败计数 ----
    # "完全失败" 在 REPORT 里定义为 reward == 0.0（方块完全没被推动）
    # "明显失败" 定义为 reward < 0.5
    c.check_int('epoch300 reward==1.0', 27, sum(1 for v in a300 if v == 1.0))
    c.check_int('epoch300 reward==0.0', 0, sum(1 for v in a300 if v == 0.0))
    c.check_int('epoch300 reward<0.5', 1, sum(1 for v in a300 if v < 0.5))
    c.check_int('epoch500 reward==1.0', 32, sum(1 for v in a500 if v == 1.0))
    c.check_int('epoch500 reward==0.0', 2, sum(1 for v in a500 if v == 0.0))
    c.check_int('epoch500 reward<0.5', 3, sum(1 for v in a500 if v < 0.5))
    c.check_int('official reward==1.0', 22, sum(1 for v in off if v == 1.0))
    c.check_int('official reward==0.0', 3, sum(1 for v in off if v == 0.0))
    c.check_int('official reward<0.5', 4, sum(1 for v in off if v < 0.5))

    # ---- 配对 t（REPORT §8.1）----
    c.check('t(epoch300 - official)', 1.59, paired_t(a300, off), 6e-3)
    c.check('t(epoch500 - official)', 0.56, paired_t(a500, off), 6e-3)
    c.check('mean(epoch300-official)', 0.0566, mean([x - y for x, y in zip(a300, off)]), 5e-5)
    c.check('mean(epoch500-official)', 0.0227, mean([x - y for x, y in zip(a500, off)]), 5e-5)

    # ---- 相关性（REPORT §8.2）----
    c.check('corr(epoch300, official)', 0.119, corr(a300, off), 6e-3)
    c.check('corr(epoch500, official)', 0.279, corr(a500, off), 6e-3)
    c.check('corr(epoch300, epoch500)', 0.641, corr(a300, a500), 6e-3)

    # ---- 成功/失败四格表（REPORT §8.2）----
    T = 0.95
    both = sum(1 for x, y in zip(a300, off) if x >= T and y >= T)
    ours = sum(1 for x, y in zip(a300, off) if x >= T and y < T)
    offo = sum(1 for x, y in zip(a300, off) if x < T and y >= T)
    none = sum(1 for x, y in zip(a300, off) if x < T and y < T)
    c.check_int('两者都成功', 40, both)
    c.check_int('仅我们成功', 4, ours)
    c.check_int('仅官方成功', 3, offo)
    c.check_int('两者都失败', 3, none)
    c.check_int('一致率分子', 43, both + none)

    # ---- 50 种子扫描（REPORT §8.4/8.5/8.6、docs/08 §4-§5）----
    with open(os.path.join(RES, 'scan50_epoch300.json')) as f:
        R = json.load(f)
    mc = [r['maxcov'] for r in R]
    am = [r['argmax'] for r in R]
    last = [r['last'] for r in R]
    pe = [r['pos_err'] for r in R]
    ae = [math.degrees(r['ang_err']) for r in R]
    score = mean([min(v / 0.95, 1.0) for v in mc])

    c.check_int('扫描回合数', 50, len(R))
    c.check('扫描得分（官方口径）', 0.9831, score, 5e-5)
    c.check_int('coverage>=0.95 回合', 25, sum(1 for v in mc if v >= 0.95))
    c.check_int('峰值在 150 步后', 42, sum(1 for v in am if v >= 150))
    c.check_int('峰值在 200 步后', 31, sum(1 for v in am if v >= 200))
    c.check_int('峰值在 250 步后', 16, sum(1 for v in am if v >= 250))
    c.check_int('峰值正好 300（被截断）', 1, sum(1 for v in am if v == 300))
    c.check_int('覆盖率 <0.80', 1, sum(1 for v in mc if v < 0.80))
    c.check_int('覆盖率 0.80-0.90', 4, sum(1 for v in mc if 0.80 <= v < 0.90))
    c.check_int('覆盖率 0.90-0.95', 20, sum(1 for v in mc if 0.90 <= v < 0.95))

    win = [i for i, v in enumerate(mc) if v >= 0.95]
    fail = [i for i, v in enumerate(mc) if v < 0.95]
    c.check('成功组位置误差中位', 1.7, median([pe[i] for i in win]), 0.2)
    c.check('失败组位置误差中位', 3.1, median([pe[i] for i in fail]), 0.2)
    c.check('成功组角度误差中位', 0.6, median([ae[i] for i in win]), 0.15)
    c.check('失败组角度误差中位', 1.5, median([ae[i] for i in fail]), 0.15)
    c.check('失败组位置误差最大', 11.0, max(pe), 0.5)
    c.check('失败组角度误差最大', 4.2, max(ae), 0.15)

    drop = [m - l for m, l in zip(mc, last)]
    c.check('峰值->末帧下降中位', 0.120, median(drop), 6e-3)
    c.check_int('下降>0.2 的回合', 12, sum(1 for v in drop if v > 0.2))
    c.check('最大下降', 0.707, max(drop), 6e-3)
    c.check_int('末帧仍 >=0.95', 2, sum(1 for v in last if v >= 0.95))

    # ---- 训练日志（REPORT §6.3）----
    log = os.path.join(RES, 'train_logs.json.txt')
    rolls = []
    with open(log) as f:
        for line in f:
            line = line.strip()
            if line.startswith('{'):
                r = json.loads(line)
                if 'test/mean_score' in r:
                    rolls.append(r)
    c.check_int('训练日志 rollout 记录数', 12, len(rolls))
    first = rolls[0]
    c.check('epoch0 test_score', 0.1119, first['test/mean_score'], 5e-5)
    best = max(r['test/mean_score'] for r in rolls)
    c.check('训练中最高 test_score', 0.9619, best, 5e-5)

    bad = c.report()
    if bad and a.strict:
        print(f'\n{bad} 项与报告不符（--strict 模式退出码 1）')
        return 1
    if bad:
        print(f'\n注意: {bad} 项偏差，可能报告用了不同取整或数据已更新')
    return 0


if __name__ == '__main__':
    sys.exit(main())
