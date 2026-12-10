# CSV转换为当前模型的DATA

程序只用csv、pathlib、pprint标准库。先解压，再运行python csv_to_data.py，可看到两个字典；运行它不会调用求解器。

## 核心过程

CSV表头 -> csv.DictReader每行字典 -> 按字段转换int/float -> 产品/日期/机器等索引 -> 原有DATA。
读取CSV不改变数学模型。转换完成的DATA可直接传给已有build_and_solve(DATA)与print_result(DATA,res,model)。

## 库存样例

inventory/products.csv：每产品一行，记录初存、终存、入库延迟、加工时间、准备时间/费用和BOM。
inventory/daily.csv：每产品每天一行，记录需求、当日生产费与日末成品库存费。
inventory/days.csv：每天一行，记录产能、采购上限/单价与原料持有费。
原料初存与期末最低储备由题面通过函数参数传入，本样例为4和2。它们不是从其他列推算的。

```python
from pathlib import Path
from csv_to_data import load_inventory_csv

BASE = Path(__file__).resolve().parent
DATA = load_inventory_csv(BASE / "inventory", raw_initial=4, raw_final_min=2)
res, model = build_and_solve(DATA)
solution = print_result(DATA, res, model)
```

把csv_to_data.py及inventory文件夹放到已有库存脚本旁边，在已有脚本中加入上面的import和读取调用。保留原来的建模/输出函数；替换原来手工写DATA字典的入口即可。

## 排程样例

scheduling/processing.csv：每个合法工序机器组合一行。机器列用1、2、3，不写M1、M2；不合格组合不写行，也不能填写0小时代替不合格。
scheduling/routes.csv：工序链，用job、sequence、operation表示；读取时按sequence排序，不依赖CSV行顺序。
scheduling/jobs.csv：每作业一行，记录释放、交期、每小时延期罚费。
维护窗口、目标、硬截止和有依据的界通过函数参数传入。本例horizon=8，cost_upper=10来自当前练习的已验证方案，不是通用常数。

```python
from pathlib import Path
from csv_to_data import load_scheduling_csv

BASE = Path(__file__).resolve().parent
DATA = load_scheduling_csv(
    BASE / "scheduling", horizon=8,
    maintenance=(1, 2, 4), objective="makespan", cost_upper=10,
)
res, model = build_and_solve(DATA)
solution = print_result(DATA, res, model)
```

## 根据实际文件修改

- 所有示例日期从1编号，代码列表下标从0开始，故t=int(row["day"])-1。
- DictReader读入的值都是字符串。件数/期数/整数编号用int；小时、kg、费用用float，不能都int化。
- 本读取器的整数列按1、2等写法读取；若实际文件为"2.0"，可先确认浮点值确为整数再转int，不能把"2.5"直接截断。
- CSV表头如果是中文，例如"产品"、"日期"，读取时改成row["产品"]、row["日期"]。字段名称是精确匹配的。
- utf-8-sig兼容Excel导出的UTF-8 BOM。若文件确为GBK编码，read_rows中encoding改为gb18030。TSV文件把DictReader的delimiter设为"\t"。
- CSV行不必预先排序，程序按日期或工艺序号整理。缺失、重复或不完整字段会报错，避免把漏数据默认为0。这是输入格式检查，不是求解结果业务检查。
- 如果给出的文件是宽表（例如operation,M1,M2,M3），要逐机器列读取；空白或明确标记为不允许的单元格不创建processing[j][m]。
- 如果是Excel，可先导出CSV，沿用以上做法。
- 如果JSON已按DATA结构保存，可用json.load读入；注意JSON对象键只能是字符串，排程机器编号需要与maintenance中的编号统一为int。

本次实测：读入的两套DATA与已有手写字典一致；传入已有代码得到库存112.5、维护排程8；CSV行倒序、UTF-8 BOM、工艺序号排序和独立目录启动均通过。
