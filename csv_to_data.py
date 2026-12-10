"""CSV -> 当前库存/排程代码需要的DATA。只用Python标准库。
CSV表头与本例一致时可直接使用；真实文件表头不同需修改字段映射。
运行本文件会读取旁边的样例CSV并打印DATA，不调用求解器。
"""
import csv
from pathlib import Path
from pprint import pprint


def read_rows(file):
    # utf-8-sig同时兼容带BOM和不带BOM的UTF-8文件。
    with open(file, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows


def load_inventory_csv(folder, raw_initial, raw_final_min):
    """读取products.csv、daily.csv、days.csv；标量原料边界由题面传入。"""
    folder = Path(folder)
    products = read_rows(folder / "products.csv")
    daily = read_rows(folder / "daily.csv")
    days = read_rows(folder / "days.csv")

    # 先按日期编号整理公共数据，不依赖文件中行的排列顺序。
    day_rows = {}
    for row in days:
        day = int(row["day"])
        if day in day_rows:
            raise ValueError(f"days.csv日期重复：{day}")
        day_rows[day] = row
    T = len(day_rows)
    if T == 0 or sorted(day_rows) != list(range(1, T + 1)):
        raise ValueError("本读取器要求日期完整编号为1到T")

    DATA = {
        "demand": {}, "initial": {}, "final": {}, "lead": {},
        "processing": {}, "setup_time": {}, "unit_cost": {},
        "setup_cost": {}, "hold": {}, "bom": {},
        "capacity": [], "buy_limit": [], "buy_price": [], "raw_hold": [],
        "use_raw": True,
        "raw_initial": float(raw_initial),
        "raw_final_min": float(raw_final_min),
    }

    # CSV内容读入时都是字符串，逐字段转换成整数或浮点数。
    for row in products:
        p = row["product"].strip()
        if p in DATA["initial"]:
            raise ValueError(f"产品重复：{p}")
        DATA["initial"][p] = int(row["initial"])
        DATA["final"][p] = int(row["final"])
        DATA["lead"][p] = int(row["lead"])
        DATA["processing"][p] = float(row["processing"])
        DATA["setup_time"][p] = float(row["setup_time"])
        DATA["setup_cost"][p] = float(row["setup_cost"])
        DATA["bom"][p] = float(row["bom"])
        # 先留空，再按day-1写入；漏行时不偷偷当成0。
        DATA["demand"][p] = [None] * T
        DATA["unit_cost"][p] = [None] * T
        DATA["hold"][p] = [None] * T

    for row in daily:
        p = row["product"].strip()
        t = int(row["day"]) - 1
        if p not in DATA["demand"] or not 0 <= t < T:
            raise ValueError("daily.csv含未知产品或日期")
        if DATA["demand"][p][t] is not None:
            raise ValueError(f"产品日期重复：{p}，第{t+1}天")
        DATA["demand"][p][t] = int(row["demand"])
        DATA["unit_cost"][p][t] = float(row["unit_cost"])
        DATA["hold"][p][t] = float(row["hold"])

    for p in DATA["demand"]:
        if None in DATA["demand"][p]:
            raise ValueError(f"缺少{p}某天的数据")

    for day in range(1, T + 1):
        row = day_rows[day]
        DATA["capacity"].append(float(row["capacity"]))
        DATA["buy_limit"].append(float(row["buy_limit"]))
        DATA["buy_price"].append(float(row["buy_price"]))
        DATA["raw_hold"].append(float(row["raw_hold"]))
    return DATA


def load_scheduling_csv(folder, horizon, maintenance=None,
                        objective="makespan", cost_upper=None, deadline=None):
    """读取jobs.csv、routes.csv、processing.csv，适用于每作业一条工序链。"""
    folder = Path(folder)
    jobs = read_rows(folder / "jobs.csv")
    routes = read_rows(folder / "routes.csv")
    processing = read_rows(folder / "processing.csv")

    DATA = {
        "processing": {}, "routes": {}, "release": {}, "due": {}, "penalty": {},
        "horizon": float(horizon), "maintenance": maintenance,
        "objective": objective, "cost_upper": cost_upper, "deadline": deadline,
    }
    route_order = {}
    for row in jobs:
        r = row["job"].strip()
        if r in route_order:
            raise ValueError(f"作业重复：{r}")
        DATA["release"][r] = float(row["release"])
        DATA["due"][r] = float(row["due"])
        DATA["penalty"][r] = float(row["penalty"])
        DATA["routes"][r] = []
        route_order[r] = {}

    for row in processing:
        j = row["operation"].strip()
        m = int(row["machine"])  # 与maintenance中的机器编号保持同为整数。
        if j not in DATA["processing"]:
            DATA["processing"][j] = {}
        if m in DATA["processing"][j]:
            raise ValueError(f"工序机器组合重复：{j}, M{m}")
        DATA["processing"][j][m] = float(row["hours"])

    for row in routes:
        r = row["job"].strip()
        order = int(row["sequence"])
        j = row["operation"].strip()
        if r not in route_order:
            raise ValueError(f"未知作业：{r}")
        if order in route_order[r]:
            raise ValueError(f"作业{r}工序序号重复：{order}")
        route_order[r][order] = j

    assigned = set()
    for r in route_order:
        # 按sequence排序，不能根据CSV行顺序猜工艺先后。
        for order in sorted(route_order[r]):
            j = route_order[r][order]
            if j in assigned:
                raise ValueError(f"工序重复出现在路线中：{j}")
            DATA["routes"][r].append(j)
            assigned.add(j)
        if not DATA["routes"][r]:
            raise ValueError(f"作业{r}没有工序")
    if assigned != set(DATA["processing"]):
        raise ValueError("routes与processing的工序集合不一致")
    return DATA


if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent
    inventory_data = load_inventory_csv(
        BASE / "inventory", raw_initial=4.0, raw_final_min=2.0
    )
    print("库存DATA：")
    pprint(inventory_data, sort_dicts=False)

    scheduling_data = load_scheduling_csv(
        BASE / "scheduling", horizon=8.0,
        maintenance=(1, 2.0, 4.0), objective="makespan", cost_upper=10.0
    )
    print("\n排程DATA：")
    pprint(scheduling_data, sort_dicts=False)
