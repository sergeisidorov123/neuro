import { execFileSync } from "node:child_process";
import { join } from "node:path";
import { rm } from "node:fs/promises";
import { fileURLToPath, pathToFileURL } from "node:url";

const [python, modules, only] = process.argv.slice(2);
const { Workbook, SpreadsheetFile } = await import(
    pathToFileURL(join(modules, "@oai", "artifact-tool", "dist", "artifact_tool.mjs")).href
);
const folder = fileURLToPath(new URL(".", import.meta.url));
const root = fileURLToPath(new URL("..", import.meta.url));
const data = JSON.parse(execFileSync(python, ["-c", `
import pandas as pd
from nhanes_data import ROOT, BASE, EXAM, LAB

data = pd.read_csv(ROOT / "data/nhanes_analysis.csv")
train = data.cycle < 2015
raw = data[BASE + EXAM + LAB]
clean = raw.fillna(raw[train].median())
scaled = ((clean - clean[train].mean()) / clean[train].std()).clip(-5, 5)
scaled["target"] = data.target
training_rows = scaled[train]
validation_rows = scaled[data.cycle == 2015]
test_rows = scaled[data.cycle == 2017]

def sample(rows, count):
    n_positive = round(count * rows.target.mean())
    return pd.concat([
        rows[rows.target == 0].sample(n=count-n_positive, random_state=42),
        rows[rows.target == 1].sample(n=n_positive, random_state=42),
    ]).sample(frac=1, random_state=42)

print(pd.Series({
    "train_quick": sample(training_rows, 1200).values.tolist(),
    "validation_quick": sample(validation_rows, 1000).values.tolist(),
    "test_quick": sample(test_rows, 1000).values.tolist(),
    "train": scaled[train].values.tolist(),
    "validation": scaled[data.cycle == 2015].values.tolist(),
    "test": scaled[data.cycle == 2017].values.tolist(),
}).to_json(double_precision=15))
`], { cwd: root, encoding: "utf8", maxBuffer: 32 * 1024 * 1024 }));

const header = [...Array.from({ length: 23 }, (_, index) => "X" + (index + 1)), "D1"];
const smoke = data.train.filter(row => row[23] === 0).slice(0, 3)
    .concat(data.train.filter(row => row[23] === 1).slice(0, 3));

for (const [name, rows] of Object.entries({ import_check: smoke, ...data })) {
    if (only && !only.split(",").includes(name)) continue;
    const workbook = Workbook.create();
    const sheet = workbook.worksheets.add("Sheet1");
    const values = [header, ...rows];
    sheet.getRangeByIndexes(0, 0, values.length, header.length).values = values;
    const output = await SpreadsheetFile.exportXlsx(workbook);
    const path = join(folder, name + ".xlsx");
    await output.save(path);
    await rm(path + ".inspect.ndjson", { force: true });
    console.log(name, rows.length, rows.reduce((sum, row) => sum + row[23], 0));
}
