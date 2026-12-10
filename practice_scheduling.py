"""机器排程：DATA -> build_and_solve -> print_result。
只输出结果，不自动检查求解后的矩阵约束或业务规则。
适用：每作业一条工序链，可选机器，最多一个维护窗口。
"""
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


DATA = {
    # processing[工序][合格机器] = 加工小时；不合格机器不写入字典。
    "processing": {
        "A1": {1: 3, 2: 2},
        "A2": {2: 4, 3: 3},
        "B1": {1: 2, 3: 3},
        "B2": {1: 4, 2: 2},
        "C1": {2: 3, 3: 2},
        "C2": {1: 3, 3: 4},
    },
    "routes": {"A": ["A1", "A2"], "B": ["B1", "B2"], "C": ["C1", "C2"]},
    "release": {"A": 0, "B": 1, "C": 0},  # 作业最早开工，不是固定开工。
    "maintenance": (1, 2.0, 4.0),  # (机器, 开始, 结束)；无维护改为None。
    "objective": "makespan",  # makespan：最大完工；tardiness：加权延期费。
    "horizon": 8.0,  # 完工目标的优化上界：本题已有合法8小时排程。
    "due": {"A": 6, "B": 6, "C": 7},
    "penalty": {"A": 1, "B": 8, "C": 2},  # 元/晚交小时。
    "cost_upper": 10.0,  # 延期目标的可行费用上界，由已有排程得到。
    "deadline": None,  # 若业务规定全部工序硬截止，可填该时刻。
}


def build_and_solve(DATA, time_limit=60.0):
    processing, routes = DATA["processing"], DATA["routes"]
    operations = list(processing)
    objective = DATA["objective"]
    maintenance = DATA["maintenance"]
    if objective not in ("makespan", "tardiness"):
        raise ValueError("objective应为makespan或tardiness")

    # 1. 确定有效时间范围；换数据时，horizon/cost_upper必须重新论证。
    B = None
    if DATA.get("deadline") is not None:
        H = float(DATA["deadline"])  # 业务硬界，不套用旧可行费用截断。  #对应大M约束
    elif objective == "tardiness" and DATA.get("cost_upper") is not None:
        if any(DATA["penalty"][r] <= 0 for r in routes):
            raise ValueError("用费用上界推时间界要求所有罚费权重为正")
        B = float(DATA["cost_upper"])
        H = max(DATA["due"][r] + B / DATA["penalty"][r] for r in routes)
    else:
        H = float(DATA["horizon"])  # 必须是当前目标下已证明有效的界。
    M = max(H, maintenance[2] if maintenance is not None else 0.0)

    # 每个作业是一条链，链内已有工艺前置，不另建自由顺序。
    owner = {j: r for r, route in routes.items() for j in route}
    pairs = [(j, k) for j, k in combinations(operations, 2)
             if owner[j] != owner[k] and set(processing[j]) & set(processing[k])]
    calendar_operations = []
    if maintenance is not None:
        machine, begin, end = maintenance
        calendar_operations = [j for j in operations if machine in processing[j]]

    # 2. 决策变量、目标系数、上下界和变量域。
    idx, c, lower, upper, integer = {}, [], [], [], []

    def var(key, cost=0.0, lb=0.0, ub=np.inf, kind=0):
        idx[key] = len(c)
        c.append(cost); lower.append(lb); upper.append(ub); integer.append(kind)

    for j in operations:
        for m in processing[j]:
            var(("x", j, m), ub=1, kind=1)
    for j, k in pairs:
        var(("z", j, k), ub=1, kind=1)
    for j in calendar_operations:
        var(("u1", j), ub=1, kind=1)  # 维护前完成。
        var(("u2", j), ub=1, kind=1)  # 维护后开始。
    for j in operations:
        r = owner[j]
        release = DATA["release"][r] if j == routes[r][0] else 0.0
        var(("S", j), lb=release, ub=H)  # 起止时刻连续，kind默认0。
        var(("C", j), ub=H)
    var("Cmax", cost=1.0 if objective == "makespan" else 0.0, ub=H)
    if objective == "tardiness":
        for r in routes:
            var(("T", r), cost=DATA["penalty"][r])

    # 3. 构造约束：row_lb <= row @ values <= row_ub。
    rows, row_lb, row_ub = [], [], []

    def add(coeff, lb=-np.inf, ub=np.inf):
        row = np.zeros(len(c))
        for column, value in coeff.items():
            row[column] += value
        rows.append(row); row_lb.append(lb); row_ub.append(ub)

    for j in operations:
        # 每道工序恰好选择一台合格机器。
        add({idx["x", j, m]: 1 for m in processing[j]}, 1, 1)
        # C_j - S_j - sum_m p_jm*x_jm = 0。
        coeff = {idx["C", j]: 1, idx["S", j]: -1}
        for m in processing[j]:
            coeff[idx["x", j, m]] = -processing[j][m]
        add(coeff, 0, 0)
        add({idx["C", j]: 1, idx["Cmax"]: -1}, ub=0)

    # 工艺前置：上一工序完成后，下一工序才能开始。
    for route in routes.values():
        for j, k in zip(route, route[1:]):
            add({idx["C", j]: 1, idx["S", k]: -1}, ub=0)

    # 同机互斥：每个无序工序对只创建一个z，两条式分别选方向。
    for j, k in pairs:
        for m in sorted(set(processing[j]) & set(processing[k])):
            # C_j - M*(3-z_jk-x_jm-x_km) <= S_k。
            add({idx["C", j]: 1, idx["S", k]: -1,
                 idx["z", j, k]: M,
                 idx["x", j, m]: M, idx["x", k, m]: M}, ub=3*M)
            # C_k - M*(2+z_jk-x_jm-x_km) <= S_j。
            add({idx["C", k]: 1, idx["S", j]: -1,
                 idx["z", j, k]: -M,
                 idx["x", j, m]: M, idx["x", k, m]: M}, ub=2*M)

    # 维护：选中维护机器时，必须在前/后两段中恰选一段。
    for j in calendar_operations:
        add({idx["u1", j]: 1, idx["u2", j]: 1,
             idx["x", j, machine]: -1}, 0, 0)
        add({idx["C", j]: 1, idx["u1", j]: M}, ub=begin+M)
        add({idx["S", j]: 1, idx["u2", j]: -M}, lb=end-M)

    # 延期按作业末工序完成计费，T_r允许非整数小时。
    if objective == "tardiness":
        for r, route in routes.items():
            add({idx["C", route[-1]]: 1, idx["T", r]: -1}, ub=DATA["due"][r])
        if B is not None:  #目标上界
            add({idx["T", r]: DATA["penalty"][r] for r in routes}, ub=B)

    # 4. 求解并返回结果；这里不进行求解后业务检查。
    model = {"idx": idx, "c": np.array(c), "lower": np.array(lower),
             "upper": np.array(upper), "integer": np.array(integer),
             "A": np.array(rows), "lb": np.array(row_lb), "ub": np.array(row_ub),
             "H": H, "M": M, "B": B}
    res = milp(c=model["c"], integrality=model["integer"],
               bounds=Bounds(model["lower"], model["upper"]),
               constraints=LinearConstraint(model["A"], model["lb"], model["ub"]),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    return res, model


def print_result(DATA, res, model):
    """只输出变量与排程汇总，不验证约束或宣布业务检查通过。"""
    names = {0: "最优", 1: "达到时间或迭代限制", 2: "不可行",
             3: "无界", 4: "其他错误"}
    print("状态：", names.get(res.status, "未知"), res.message)
    print("变量/二元变量/约束：", len(model["c"]),
          int(sum(model["integer"])), len(model["lb"]))
    print("H/M/费用上界：", model["H"], model["M"], model["B"])
    print("目标/下界/Gap：", res.fun, getattr(res, "mip_dual_bound", None),
          getattr(res, "mip_gap", None))
    if res.status not in (0, 1) or res.x is None:
        print("无可读取的候选解。")
        return None
    if res.status == 1:
        print("以下为当前候选方案，尚未证明最优。")

    idx, values = model["idx"], res.x
    processing, routes = DATA["processing"], DATA["routes"]
    x = {j: {m: values[idx["x", j, m]] for m in processing[j]} for j in processing}
    start = {j: values[idx["S", j]] for j in processing}
    finish = {j: values[idx["C", j]] for j in processing}
    schedule, by_machine = {}, {}

    print("\n工序 机器 开始 完成")
    for j in processing:
        # 从返回的二元变量读取机器；不改变连续起止时刻。
        m = max(processing[j], key=lambda m: x[j][m])
        schedule[j] = (m, start[j], finish[j])
        by_machine.setdefault(m, []).append((start[j], finish[j], j))
        print(j, f"M{m}", f"{start[j]:.6g}", f"{finish[j]:.6g}")

    print("\n逐机器排程：")
    for m in sorted(by_machine):
        intervals = sorted(by_machine[m])
        print(f"M{m}:", "; ".join(f"{j}[{s:.6g}, {e:.6g}]" for s, e, j in intervals))
    if DATA["maintenance"] is not None:
        m, begin, end = DATA["maintenance"]
        print(f"维护窗口：M{m} [{begin:.6g}, {end:.6g}]")
        print("工序 维护前u1 维护后u2")
        for j in processing:
            if m in processing[j]:
                print(j, f'{values[idx["u1", j]]:.6g}', f'{values[idx["u2", j]]:.6g}')

    actual_max = max(finish.values())
    print(f"\n模型Cmax变量：{values[idx['Cmax']]:.6g}")
    print(f"按返回时刻汇总的最大完工时间：{actual_max:.6g}")
    fee = None
    if DATA["objective"] == "tardiness":
        print("\n作业 完工 交期 模型T 按完工时刻计算的晚交 费用")
        fee = 0.0
        for r, route in routes.items():
            delivery = finish[route[-1]]
            late = max(0.0, delivery-DATA["due"][r])
            charge = DATA["penalty"][r]*late
            fee += charge
            print(r, f"{delivery:.6g}", f'{DATA["due"][r]:.6g}',
                  f'{values[idx["T", r]]:.6g}', f"{late:.6g}", f"{charge:.6g}")
        print(f"按返回完工时刻汇总的延期费用：{fee:.6g}")
    return {"x": x, "S": start, "C": finish, "schedule": schedule,
            "makespan": actual_max, "fee": fee}


if __name__ == "__main__":
    res, model = build_and_solve(DATA)
    solution = print_result(DATA, res, model)
