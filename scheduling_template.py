"""排程模板：可选机器、工序链、单维护窗口、Cmax或加权延期。
运行：python scheduling_template.py --case baseline
变式：--case maintenance；--case tardiness；--case deadline。
所有时间连续，不取整。每个作业是一条包含全部工序的链。
"""
import argparse
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


# [A] 原始数据。破折号/不合格机器直接不放入processing。
def make_data(case="baseline"):
    d = {
        "processing": {
            "A1": {1: 3, 2: 2}, "A2": {2: 4, 3: 3},
            "B1": {1: 2, 3: 3}, "B2": {1: 4, 2: 2},
            "C1": {2: 3, 3: 2}, "C2": {1: 3, 3: 4},
        },
        "routes": {"A": ["A1", "A2"], "B": ["B1", "B2"], "C": ["C1", "C2"]},
        "release": {"A": 0, "B": 1, "C": 0},
        "maintenance": None,  # 或(机器号, 维护开始, 维护结束)。
        "objective": "makespan", "deadline": None,
        "due": {"A": 6, "B": 6, "C": 7},
        "penalty": {"A": 1, "B": 8, "C": 2},
        # 已有可行排程，必须先验算，不能只写一个无依据的H。
        "reference": {
            "A1": (2, 0, 2), "A2": (3, 2, 5),
            "B1": (1, 1, 3), "B2": (2, 3, 5),
            "C1": (3, 0, 2), "C2": (1, 3, 6),
        },
    }
    if case in ("maintenance", "tardiness"):
        d["maintenance"] = (1, 2.0, 4.0)
        d["reference"] = {
            "A1": (2, 0, 2), "A2": (3, 5, 8),
            "B1": (3, 2, 5), "B2": (2, 5, 7),
            "C1": (3, 0, 2), "C2": (1, 4, 7),
        }
    if case == "tardiness":
        d["objective"] = "tardiness"
    if case == "deadline":
        d["deadline"] = 5.0  # 硬业务条件，基线最优6，故本变式不可行。
    return d


# [B] 按真实机器区间检查，不读取z/u来证明自己正确。
def check_business(d, schedule, check_deadline=True, tol=1e-6):
    processing, routes = d["processing"], d["routes"]
    if set(schedule) != set(processing):
        raise ValueError("工序遗漏或多余")
    by_machine = {}
    for j, (m, start, finish) in schedule.items():
        if m not in processing[j]:
            raise ValueError(f"{j}机器无资格")
        if not np.isfinite(start) or not np.isfinite(finish) or start < -tol:
            raise ValueError("起止时刻无效")
        if abs(finish-start-processing[j][m]) > tol:
            raise ValueError(f"{j}加工时长错误")
        if d["maintenance"] is not None:
            machine, a, b = d["maintenance"]
            if m == machine and not (finish <= a+tol or start >= b-tol):
                raise ValueError(f"{j}跨维护窗口")
        by_machine.setdefault(m, []).append((start, finish, j))
    details, fee = [], 0.0
    for job, route in routes.items():
        if schedule[route[0]][1] < d["release"][job]-tol:
            raise ValueError("违反作业最早开工")
        for j, k in zip(route, route[1:]):
            if schedule[j][2] > schedule[k][1]+tol:
                raise ValueError(f"违反工艺前置{j}->{k}")
        delivery = schedule[route[-1]][2]  # 注意末工序，而非首工序。
        late = max(0.0, delivery-d["due"][job])
        charge = d["penalty"][job]*late
        fee += charge
        details.append((job, delivery, late, charge))
    for m, intervals in by_machine.items():
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if previous[1] > current[0]+tol:
                raise ValueError(f"机器{m}加工重叠")
    actual_max = max(end for m, start, end in schedule.values())
    if check_deadline and d["deadline"] is not None and actual_max > d["deadline"]+tol:
        raise ValueError("违反硬截止")
    return actual_max, fee, details, by_machine


# [C] 没有手工参考解时，可构造保守的串行可行解，不调用优化器。
def serial_reference(d):
    clock, schedule = 0.0, {}
    for job, route in d["routes"].items():
        for j in route:
            m = min(d["processing"][j], key=d["processing"][j].get)
            duration = d["processing"][j][m]
            start = max(clock, d["release"][job])
            if d["maintenance"] is not None:
                machine, a, b = d["maintenance"]
                if m == machine and start < b and start+duration > a:
                    start = b
            clock = start+duration
            schedule[j] = (m, start, clock)
    return schedule


# [D] 根据目标推导时间界；B为可行费用，不把旧Cmax当新目标上界。
def valid_bounds(d):
    flat = [j for route in d["routes"].values() for j in route]
    if len(flat) != len(set(flat)) or set(flat) != set(d["processing"]):
        raise ValueError("工艺链必须无重复且覆盖全部工序")
    if any(not route for route in d["routes"].values()):
        raise ValueError("工艺链不能为空")
    if any(not choices or any(p <= 0 for p in choices.values())
           for choices in d["processing"].values()):
        raise ValueError("每道工序须有合格机器且工时为正")
    reference = d["reference"] if d["reference"] is not None else serial_reference(d)
    ref_max, ref_fee, _, _ = check_business(d, reference, check_deadline=False)
    if d["deadline"] is not None:
        H, B = float(d["deadline"]), None  # 业务本身给定硬时间界。
    elif d["objective"] == "makespan":
        H, B = ref_max, None
    elif d["objective"] == "tardiness":
        if any(w <= 0 for w in d["penalty"].values()):
            raise ValueError("本费用界推导要求所有罚费权重为正")
        B = ref_fee
        H = max(d["due"][r]+B/d["penalty"][r] for r in d["routes"])
    else:
        raise ValueError("未知目标")
    # M>=H解除同机分支，M>=维护结束解除维护后式。
    M = max(H, d["maintenance"][2] if d["maintenance"] is not None else 0)
    return H, M, B


# [E] 变量、目标、约束。链内先后已确定，只对不同作业建自由顺序。
def build_and_solve(d, time_limit=60.0):
    H, M, B = valid_bounds(d)
    processing, routes = d["processing"], d["routes"]
    ops = list(processing)
    owner = {j: r for r, route in routes.items() for j in route}
    pairs = [(j, k) for j, k in combinations(ops, 2)
             if owner[j] != owner[k] and set(processing[j]) & set(processing[k])]
    idx, c, lo, hi, integer = {}, [], [], [], []

    def var(key, cost=0, lb=0, ub=np.inf, kind=0):
        idx[key] = len(c)
        c.append(cost); lo.append(lb); hi.append(ub); integer.append(kind)

    for j in ops:
        for m in processing[j]:
            var(("x", j, m), ub=1, kind=1)
    for j, k in pairs:
        var(("z", j, k), ub=1, kind=1)
    calendar_ops = []
    if d["maintenance"] is not None:
        machine, a, b = d["maintenance"]
        calendar_ops = [j for j in ops if machine in processing[j]]
        for j in calendar_ops:
            var(("u1", j), ub=1, kind=1)
            var(("u2", j), ub=1, kind=1)
    for j in ops:
        lb = d["release"][owner[j]] if j == routes[owner[j]][0] else 0
        var(("S", j), lb=lb, ub=H)
        var(("C", j), ub=H)
    var(("Cmax",), cost=int(d["objective"] == "makespan"), ub=H)
    if d["objective"] == "tardiness":
        for r in routes:
            var(("T", r), cost=d["penalty"][r])
    rows, rlo, rhi = [], [], []

    def add(coeff, lb=-np.inf, ub=np.inf):
        row = np.zeros(len(c))
        for column, value in coeff.items():
            row[column] += value
        rows.append(row); rlo.append(lb); rhi.append(ub)

    for j in ops:
        add({idx["x", j, m]: 1 for m in processing[j]}, 1, 1)
        coeff = {idx["C", j]: 1, idx["S", j]: -1}
        coeff.update({idx["x", j, m]: -p for m, p in processing[j].items()})
        add(coeff, 0, 0)
        add({idx["C", j]: 1, idx["Cmax",]: -1}, ub=0)
    for route in routes.values():
        for j, k in zip(route, route[1:]):
            add({idx["C", j]: 1, idx["S", k]: -1}, ub=0)
    for j, k in pairs:
        for m in set(processing[j]) & set(processing[k]):
            # Cj-M(3-z-xjm-xkm)<=Sk；z=1且同机时生效。
            add({idx["C", j]: 1, idx["S", k]: -1, idx["z", j, k]: M,
                 idx["x", j, m]: M, idx["x", k, m]: M}, ub=3*M)
            # Ck-M(2+z-xjm-xkm)<=Sj；注意移项后z的系数为-M。
            add({idx["C", k]: 1, idx["S", j]: -1, idx["z", j, k]: -M,
                 idx["x", j, m]: M, idx["x", k, m]: M}, ub=2*M)
    if d["maintenance"] is not None:
        for j in calendar_ops:
            add({idx["u1", j]: 1, idx["u2", j]: 1, idx["x", j, machine]: -1}, 0, 0)
            add({idx["C", j]: 1, idx["u1", j]: M}, ub=a+M)
            add({idx["S", j]: 1, idx["u2", j]: -M}, lb=b-M)
    if d["objective"] == "tardiness":
        for r, route in routes.items():
            add({idx["C", route[-1]]: 1, idx["T", r]: -1}, ub=d["due"][r])
        if B is not None:
            add({idx["T", r]: d["penalty"][r] for r in routes}, ub=B)
    model = {"idx": idx, "c": np.array(c), "lower": np.array(lo),
             "upper": np.array(hi), "integer": np.array(integer),
             "A": np.array(rows), "lb": np.array(rlo), "ub": np.array(rhi),
             "H": H, "M": M, "B": B}
    res = milp(c=model["c"], integrality=model["integer"],
               bounds=Bounds(model["lower"], model["upper"]),
               constraints=LinearConstraint(model["A"], model["lb"], model["ub"]),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    return res, model


# [F] 数值约束检查；只检查整数列，不能把时间列一起取整。
def check_numerics(res, model, tol=1e-6):
    v = np.asarray(res.x)
    if not np.all(np.isfinite(v)):
        raise ValueError("候选含NaN或无穷")
    if np.any(v < model["lower"]-tol) or np.any(v > model["upper"]+tol):
        raise ValueError("候选违反变量界")
    lhs = model["A"] @ v
    if np.any(lhs < model["lb"]-tol) or np.any(lhs > model["ub"]+tol):
        raise ValueError("候选违反矩阵约束")
    mask = model["integer"] == 1
    if np.any(np.abs(v[mask]-np.rint(v[mask])) > tol):
        raise ValueError("候选整数精度不足")


# [G] 求解结果、原始业务及真实费用核对。
def run(d, time_limit=60.0):
    res, model = build_and_solve(d, time_limit)
    names = {0: "最优", 1: "达到时间或迭代限制", 2: "不可行",
             3: "无界", 4: "其他错误"}
    print("状态：", names.get(res.status, "未知"), res.message)
    print("有效H/M/费用上界B：", model["H"], model["M"], model["B"])
    print("变量/二元变量/约束：", len(model["c"]),
          int(sum(model["integer"])), len(model["lb"]))
    print("目标/下界/Gap：", res.fun, getattr(res, "mip_dual_bound", None),
          getattr(res, "mip_gap", None))
    if res.status not in (0, 1) or res.x is None:
        print("无可读取候选；限时无候选不等于证明不可行。")
        return res, None
    check_numerics(res, model)
    v, idx, schedule = res.x, model["idx"], {}
    for j in d["processing"]:
        chosen = [m for m in d["processing"][j] if v[idx["x", j, m]] > 0.5]
        if len(chosen) != 1:
            raise ValueError("工序没有恰选一台机器")
        schedule[j] = (chosen[0], float(v[idx["S", j]]), float(v[idx["C", j]]))
    actual_max, fee, details, by_machine = check_business(d, schedule)
    actual = actual_max if d["objective"] == "makespan" else fee
    model_value = float(model["c"] @ v)
    if res.fun is None or abs(res.fun-model_value) > 1e-6:
        raise ValueError("目标系数与返回目标不符")
    # 限时解的T或Cmax可能有松弛；真实排程费用可以更低。
    if actual > model_value+1e-6:
        raise ValueError("实际目标超过模型目标")
    if res.status == 0 and abs(actual-model_value) > 1e-6:
        raise ValueError("最优解的实际目标与模型目标不符")
    print("工序 机器 开始 完成")
    for j, (m, start, finish) in schedule.items():
        print(j, m, f"{start:.6g}", f"{finish:.6g}")
    print("作业/交付/晚交/费用：", details)
    print("实际最大完工：", actual_max, "实际延期费：", fee)
    print("原始业务检查：通过")
    if res.status == 1:
        print("候选可行，最优性尚未证明；实际候选目标：", actual)
    return res, {"schedule": schedule, "makespan": actual_max, "fee": fee}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["baseline", "maintenance", "tardiness", "deadline"],
                        default="baseline")
    args = parser.parse_args()
    run(make_data(args.case))
