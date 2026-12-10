import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


DATA = {
        "demand": {"P": [2, 1, 2], "Q": [1, 1, 1]},
        "initial": {"P": 1, "Q": 0},
        "final": {"P": 0, "Q": 0},
        "lead": {"P": 0, "Q": 0},  # 0当天可交付；1次日可交付。
        "processing": {"P": 2, "Q": 1},#每件耗费小时数
        "setup_time": {"P": 1, "Q": 1}, #对印的准备时间
        "unit_cost": {"P": [5, 7, 5], "Q": [6, 4, 6]},
        "setup_cost": {"P": 3, "Q": 4},
        "hold": {"P": [1, 1, 1], "Q": [2, 2, 2]}, #库存成本
        "capacity": [6, 6, 7],
        "use_raw": True,  #是否需要采购变量和约束
        "bom": {"P": 2, "Q": 3}, #每件消耗采购kg数
        "raw_initial": 4.0, "raw_final_min": 2.0,
        "buy_limit": [8, 5, 8], "buy_price": [3, 5, 4],
        "raw_hold": [0.5, 0.5, 0.5],
}


def build_and_solve(DATA,time_limit=60.0):
    products,periods=list(DATA["demand"]),range(len(DATA["capacity"]))
    T=len(DATA["capacity"])
    idx,c,lower,upper,integer={},[],[],[],[]

    def var(key,cost=0.0,lb=0.0,ub=np.inf,kind=0):  #默认为连续变量
        idx[key]=len(c)
        c.append(cost);lower.append(lb);upper.append(ub);integer.append(kind)

    U={p:max(0,sum(DATA["demand"][p])+DATA["final"][p]-DATA["initial"][p]) for p in products}# 计算上界
    for p in products:
        if not isinstance(DATA["lead"][p], int) or DATA["lead"][p] < 0:
            raise ValueError("lead必须是非负整数期数")
        for t in range(T):
            cap=U[p] if t+DATA["lead"][p]<T else 0  #否则最后一天不能生产，即变量为0
            var(("x",p,t),DATA["unit_cost"][p][t],ub=cap,kind=1)
            var(("y",p,t),DATA["setup_cost"][p],ub=1,kind=1)
            final=DATA["final"][p]
            var(("I",p,t),DATA["hold"][p][t],lb=final if t==T-1 else 0,ub=final if t==T-1 else np.inf,kind=1)

    if DATA["use_raw"]:
        for t in periods:
            var(("z", t), DATA["buy_price"][t], ub=DATA["buy_limit"][t])
            var(("S", t), DATA["raw_hold"][t],
                lb=DATA["raw_final_min"] if t == T - 1 else 0)

    rows,row_lb,row_ub=[],[],[]

    def add(coeff, lb=-np.inf, ub=np.inf):
        row=np.zeros(len(c)) #行数
        for column,value in coeff.items():
            row[column]+=value
        rows.append(row);row_lb.append(lb);row_ub.append(ub);

    for p in products:
        for t in range(T):
            coeff = {idx["I",p,t]:-1}
            rhs=DATA["demand"][p][t]
            if t==0:
                rhs-=DATA["initial"][p]
            else:
                coeff[idx["I",p,t-1]]=1
            production_day=t-DATA["lead"][p]
            if production_day>=0:
                coeff[idx["x",p,production_day]]=1
            add(coeff,rhs,rhs)  #等式约束
            add({idx["x", p, t]: 1, idx["y", p, t]: -U[p]}, ub=0)
            add({idx["y", p, t]: 1, idx["x", p, t]: -1}, ub=0)

    for t in periods:
        coeff={}
        for p in products:
            coeff[idx["x",p,t]]=DATA["processing"][p]
            coeff[idx["y",p,t]]=DATA["setup_time"][p]
        add(coeff,ub=DATA["capacity"][t])
        if DATA["use_raw"]:
            # 原料在加工当天投入，不能跟着成品入库延迟一起平移。
            coeff = {idx["z", t]: 1, idx["S", t]: -1}
            for p in products:
                coeff[idx["x", p, t]] = -DATA["bom"][p]
            if t > 0:
                coeff[idx["S", t-1]] = 1
            rhs = -DATA["raw_initial"] if t == 0 else 0
            add(coeff, rhs, rhs)

    model = {"idx": idx, "c": np.array(c), "lower": np.array(lower),
             "upper": np.array(upper), "integer": np.array(integer),
             "A": np.array(rows), "lb": np.array(row_lb), "ub": np.array(row_ub)}
    res=milp(c=model["c"], integrality=model["integer"],
               bounds=Bounds(model["lower"], model["upper"]),
               constraints=LinearConstraint(model["A"], model["lb"], model["ub"]),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})

    return res,model


def print_result(DATA, res, model):
    names = {0: "最优", 1: "达到时间或迭代限制", 2: "不可行",
             3: "无界", 4: "其他错误"}

    print("状态：", names.get(res.status, "未知"), res.message)
    print("变量/整数变量/约束：", len(model["c"]),
          int(sum(model["integer"])), len(model["lb"]))
    print("目标/下界/Gap：", res.fun,
          getattr(res, "mip_dual_bound", None),
          getattr(res, "mip_gap", None))

    # 安全取解判断，不是业务检查
    if res.status not in (0, 1) or res.x is None:
        print("无可读取的候选解。")
        return None

    if res.status == 1:
        print("以下为当前候选方案，尚未证明最优。")

    products = list(DATA["demand"])
    T = len(DATA["capacity"])
    idx, values = model["idx"], res.x

    # 1. 读取决策变量
    x = {p: [values[idx["x", p, t]] for t in range(T)]
         for p in products}
    y = {p: [values[idx["y", p, t]] for t in range(T)]
         for p in products}
    inventory = {p: [values[idx["I", p, t]] for t in range(T)]
                 for p in products}

    buy = raw = None
    if DATA["use_raw"]:
        buy = [values[idx["z", t]] for t in range(T)]
        raw = [values[idx["S", t]] for t in range(T)]

    # 2. 汇总每日工时，仅用于显示
    hours = [
        sum(DATA["processing"][p] * x[p][t]
            + DATA["setup_time"][p] * y[p][t]
            for p in products)
        for t in range(T)
    ]

    # 3. 输出每日计划
    header = (
        ["日期"]
        + [p + "产量" for p in products]
        + [p + "准备" for p in products]
        + [p + "库存" for p in products]
    )
    if DATA["use_raw"]:
        header += ["采购kg", "原料库存kg"]

    print("\n" + "\t".join(header + ["工时"]))

    for t in range(T):
        row = (
            [t + 1]
            + [x[p][t] for p in products]
            + [y[p][t] for p in products]
            + [inventory[p][t] for p in products]
        )
        if DATA["use_raw"]:
            row += [buy[t], raw[t]]

        # 只改变显示格式，不改变变量数值
        print("\t".join(f"{value:.6g}"
                        for value in row + [hours[t]]))

    # 4. 费用分项：按返回变量汇总，不是独立业务复算
    costs = {
        "生产": sum(
            DATA["unit_cost"][p][t] * x[p][t]
            for p in products for t in range(T)
        ),
        "准备": sum(
            DATA["setup_cost"][p] * y[p][t]
            for p in products for t in range(T)
        ),
        "成品库存": sum(
            DATA["hold"][p][t] * inventory[p][t]
            for p in products for t in range(T)
        ),
    }

    if DATA["use_raw"]:
        costs["采购"] = sum(
            DATA["buy_price"][t] * buy[t] for t in range(T)
        )
        costs["原料库存"] = sum(
            DATA["raw_hold"][t] * raw[t] for t in range(T)
        )

    print("\n费用分项（按返回变量汇总）：")
    for name, cost in costs.items():
        print(f"{name}：{cost:.6g}")
    print(f"费用合计：{sum(costs.values()):.6g}")

    # 返回结果，后续需要时再单独检查
    return {
        "x": x, "y": y, "I": inventory,
        "z": buy, "S": raw,
        "hours": hours, "costs": costs,
    }


if __name__ == "__main__":
    res, model = build_and_solve(DATA)
    solution = print_result(DATA, res, model)







