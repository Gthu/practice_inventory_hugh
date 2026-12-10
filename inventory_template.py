"""生产库存模板：整件生产、准备、可选原料采购、固定入库延迟。
运行：python inventory_template.py --case material
变式：--case leadtime；不可行诊断：--case shortage。
仅依赖 numpy、scipy。日期在代码内从0开始，打印时加1。
"""
import argparse
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


# [A] 原始题目输入。考试迁移时先逐项替换此处，不先改矩阵。
def make_data(case="material"):
    d = {
        "demand": {"P": [2, 1, 2], "Q": [1, 1, 1]},
        "initial": {"P": 1, "Q": 0},
        "final": {"P": 0, "Q": 0},
        "lead": {"P": 0, "Q": 0},  # 0当天可交付；1次日可交付。
        "processing": {"P": 2, "Q": 1},
        "setup_time": {"P": 1, "Q": 1},
        "unit_cost": {"P": [5, 7, 5], "Q": [6, 4, 6]},
        "setup_cost": {"P": 3, "Q": 4},
        "hold": {"P": [1, 1, 1], "Q": [2, 2, 2]},
        "capacity": [6, 6, 7],
        "use_raw": True,
        "bom": {"P": 2, "Q": 3},
        "raw_initial": 4.0, "raw_final_min": 2.0,
        "buy_limit": [8, 5, 8], "buy_price": [3, 5, 4],
        "raw_hold": [0.5, 0.5, 0.5],
    }
    if case in ("leadtime", "shortage"):
        # 对话中的四天模拟题：没有原料约束，Q次日入库。
        d.update({
            "demand": {"P": [2, 1, 3, 2], "Q": [1, 2, 1, 2]},
            "initial": {"P": 1, "Q": 1},
            "lead": {"P": 0, "Q": 1},
            "unit_cost": {"P": [6, 6, 7, 6], "Q": [4, 5, 4, 5]},
            "setup_cost": {"P": 8, "Q": 6},
            "hold": {"P": [1, 2, 1, 1], "Q": [3, 1, 2, 1]},
            "capacity": [8, 8, 9, 7], "use_raw": False,
        })
    if case == "shortage":
        d["capacity"][0] = 5
    return d


# [B] 决策变量、目标系数、变量界和整数域。
def build_and_solve(d, time_limit=60.0):
    products, periods = list(d["demand"]), range(len(d["capacity"]))
    T = len(d["capacity"])
    idx, c, lower, upper, integer = {}, [], [], [], []

    def var(key, cost=0.0, lb=0.0, ub=np.inf, kind=0):
        idx[key] = len(c)
        c.append(cost); lower.append(lb); upper.append(ub); integer.append(kind)

    # 无欠交/报废、无期初在制品，且不许期末留在制品。
    U = {p: max(0, sum(d["demand"][p]) + d["final"][p] - d["initial"][p])
         for p in products}
    for p in products:
        if not isinstance(d["lead"][p], int) or d["lead"][p] < 0:
            raise ValueError("lead必须是非负整数期数")
        for t in periods:
            # 期后才入库的产量禁用，避免留下未计成品库存的在制品。
            cap = U[p] if t + d["lead"][p] < T else 0
            var(("x", p, t), d["unit_cost"][p][t], ub=cap, kind=1)
            var(("y", p, t), d["setup_cost"][p], ub=1, kind=1)
            final = d["final"][p]
            var(("I", p, t), d["hold"][p][t],
                lb=final if t == T-1 else 0,
                ub=final if t == T-1 else np.inf, kind=1)
    if d["use_raw"]:
        for t in periods:
            # 公斤数允许连续，kind保持0；不取整原料变量。
            var(("z", t), d["buy_price"][t], ub=d["buy_limit"][t])
            var(("S", t), d["raw_hold"][t],
                lb=d["raw_final_min"] if t == T-1 else 0)

    # [C] 约束：每一行都是 row_lb <= row @ values <= row_ub。
    rows, row_lb, row_ub = [], [], []

    def add(coeff, lb=-np.inf, ub=np.inf):
        row = np.zeros(len(c))
        for column, value in coeff.items():
            row[column] += value
        rows.append(row); row_lb.append(lb); row_ub.append(ub)

    for p in products:
        for t in periods:
            # I_prev + 实际入库量 - I_now = demand。
            coeff = {idx["I", p, t]: -1}
            rhs = d["demand"][p][t]
            if t == 0:
                rhs -= d["initial"][p]  # 常数移到右端，不创建I_0变量。
            else:
                coeff[idx["I", p, t-1]] = 1
            production_day = t - d["lead"][p]
            if production_day >= 0:
                coeff[idx["x", p, production_day]] = 1
            add(coeff, rhs, rhs)
            # 整件正产量与准备一致：y <= x <= U*y。
            add({idx["x", p, t]: 1, idx["y", p, t]: -U[p]}, ub=0)
            add({idx["y", p, t]: 1, idx["x", p, t]: -1}, ub=0)

    for t in periods:
        coeff = {}
        for p in products:
            coeff[idx["x", p, t]] = d["processing"][p]
            coeff[idx["y", p, t]] = d["setup_time"][p]
        add(coeff, ub=d["capacity"][t])
        if d["use_raw"]:
            # 原料在加工当天投入，不能跟着成品入库延迟一起平移。
            coeff = {idx["z", t]: 1, idx["S", t]: -1}
            for p in products:
                coeff[idx["x", p, t]] = -d["bom"][p]
            if t > 0:
                coeff[idx["S", t-1]] = 1
            rhs = -d["raw_initial"] if t == 0 else 0
            add(coeff, rhs, rhs)

    model = {"idx": idx, "c": np.array(c), "lower": np.array(lower),
             "upper": np.array(upper), "integer": np.array(integer),
             "A": np.array(rows), "lb": np.array(row_lb), "ub": np.array(row_ub)}
    # [D] 调用求解器。这里只使用SciPy公开的选项。
    res = milp(c=model["c"], integrality=model["integer"],
               bounds=Bounds(model["lower"], model["upper"]),
               constraints=LinearConstraint(model["A"], model["lb"], model["ub"]),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    return res, model


# [E] 数值检查：证明返回向量满足写入求解器的模型，不替代业务检查。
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
        raise ValueError("候选整数性不足，不能直接四舍五入")


# [F] 原始业务检查：只用产量、准备和采购，重新推算库存与费用。
def check_business(d, x, y, buy, tol=1e-6):
    products, T = list(d["demand"]), len(d["capacity"])
    stock, raw = dict(d["initial"]), d.get("raw_initial", 0.0)
    fees = {k: 0.0 for k in ("生产", "准备", "成品库存", "采购", "原料库存")}
    daily = []
    for t in range(T):
        hours, consumed = 0.0, 0.0
        for p in products:
            q, on = x[p][t], y[p][t]
            if q < 0 or abs(q-round(q)) > tol or on not in (0, 1):
                raise ValueError("生产数量或准备域错误")
            if on != int(q > 0):
                raise ValueError("有生产却没准备，或有空准备")
            if t+d["lead"][p] >= T and q != 0:
                raise ValueError("期末残留尚未入库产品")
            arrival_day = t-d["lead"][p]
            received = x[p][arrival_day] if arrival_day >= 0 else 0
            stock[p] += received-d["demand"][p][t]
            if stock[p] < -tol:
                raise ValueError(f"第{t+1}天{p}欠交")
            hours += d["processing"][p]*q + d["setup_time"][p]*on
            fees["生产"] += d["unit_cost"][p][t]*q
            fees["准备"] += d["setup_cost"][p]*on
            fees["成品库存"] += d["hold"][p][t]*stock[p]
            if d["use_raw"]:
                consumed += d["bom"][p]*q
        if hours > d["capacity"][t]+tol:
            raise ValueError(f"第{t+1}天工时超限")
        if d["use_raw"]:
            if not np.isfinite(buy[t]) or not -tol <= buy[t] <= d["buy_limit"][t]+tol:
                raise ValueError("采购越界")
            raw += buy[t]-consumed
            if raw < -tol:
                raise ValueError("加工当天缺原料")
            fees["采购"] += d["buy_price"][t]*buy[t]
            fees["原料库存"] += d["raw_hold"][t]*raw
        daily.append({"stock": dict(stock), "raw": raw, "hours": hours})
    if any(abs(stock[p]-d["final"][p]) > tol for p in products):
        raise ValueError("成品终值不符")
    if d["use_raw"] and raw < d["raw_final_min"]-tol:
        raise ValueError("期末原料储备不足")
    return daily, fees


# [G] 安全取解、结果打印。状态1有候选时可验算，不称为已证最优。
def run(d, time_limit=60.0):
    res, model = build_and_solve(d, time_limit)
    names = {0: "最优", 1: "达到时间或迭代限制", 2: "不可行",
             3: "无界", 4: "其他错误"}
    print("状态：", names.get(res.status, "未知"), res.message)
    print("变量/整数变量/约束：", len(model["c"]),
          int(sum(model["integer"])), len(model["lb"]))
    print("目标/下界/Gap：", res.fun, getattr(res, "mip_dual_bound", None),
          getattr(res, "mip_gap", None))
    if res.status not in (0, 1) or res.x is None:
        print("无可读取候选；限时无候选不等于证明不可行。")
        return res, None
    check_numerics(res, model)
    idx, v = model["idx"], res.x
    products, T = list(d["demand"]), len(d["capacity"])
    x = {p: [int(round(v[idx["x", p, t]])) for t in range(T)] for p in products}
    y = {p: [int(round(v[idx["y", p, t]])) for t in range(T)] for p in products}
    buy = [float(v[idx["z", t]]) for t in range(T)] if d["use_raw"] else [0.0]*T
    daily, fees = check_business(d, x, y, buy)
    for t, row in enumerate(daily):
        for p in products:
            if abs(row["stock"][p]-v[idx["I", p, t]]) > 1e-6:
                raise ValueError("模型成品库存与独立递推不符")
        if d["use_raw"] and abs(row["raw"]-v[idx["S", t]]) > 1e-6:
            raise ValueError("模型原料库存与独立递推不符")
        print("日期", t+1, "产量", {p: x[p][t] for p in products},
              "准备", {p: y[p][t] for p in products}, "成品库存", row["stock"],
              "采购", buy[t] if d["use_raw"] else "不适用",
              "原料库存", row["raw"] if d["use_raw"] else "不适用",
              "工时", row["hours"])
    total = sum(fees.values())
    if res.fun is None or abs(total-res.fun) > 1e-6:
        raise ValueError("真实费用与求解器目标不符")
    print("五类费用：", fees, "独立复算：", total, "业务检查：通过")
    if res.status == 1:
        print("仅确认当前候选可行，最优性尚未证明。")
    return res, {"x": x, "y": y, "buy": buy, "daily": daily, "fees": fees}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["material", "leadtime", "shortage"],
                        default="material")
    args = parser.parse_args()
    run(make_data(args.case))
