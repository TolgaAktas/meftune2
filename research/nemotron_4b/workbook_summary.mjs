// Input is a list of checkpoints and a common, ordered list of evaluation protocols.
import fs from "node:fs/promises";
import {Workbook, SpreadsheetFile} from "@oai/artifact-tool";

const [input, output] = process.argv.slice(2);
const {protocols, checkpoints} = JSON.parse(await fs.readFile(input, "utf8"));
const book = Workbook.create();
const sheet = book.worksheets.add("Evaluations");

function column(index) {
  let name = "";
  for (let n = index; n > 0; n = Math.floor((n - 1) / 26)) {
    name = String.fromCharCode(65 + (n - 1) % 26) + name;
  }
  return name;
}

const firstScore = 6;
const firstCount = firstScore + protocols.length;
const lastCol = column(firstCount + 2 * protocols.length - 1);
const lastRow = 6 + checkpoints.length;
sheet.getRange("A1").format.columnWidth = 2;
sheet.getRange("B2").values = [["Qwen3.5-4B math benchmark results"]];
sheet.getRange("B3").values = [["One row per checkpoint. Blank scores are unreported. Counts follow the percentages."]];
sheet.getRange("B5:E5").values = [["Checkpoint", null, null, null]];
sheet.getRange("B6:E6").values = [["Training arm", "Step", "Training entropy\n(nats/token)", "Run"]];
for (const [col, width] of [["B", 54], ["C", 10], ["D", 20], ["E", 10]]) {
  sheet.getRange(col+"6").format.columnWidth = width;
}
for (const [i, [panel, scorer, population, cap]] of protocols.entries()) {
  const budget = cap % 1024 === 0 ? (cap / 1024) + "K" : String(cap);
  const title = panel.replace(" dev", "") + " · " + budget;
  const caption = [scorer, population].join("\n");
  const score = column(firstScore + i);
  sheet.getRange(score+"5").values = [[title]];
  sheet.getRange(score+"6").values = [[caption]];
  sheet.getRange(score+"6").format.columnWidth = 24;
  for (const [offset, label] of [scorer === "Answer coverage" ? "Answered" : "Correct", "Denominator"].entries()) {
    const col = column(firstCount + 2 * i + offset);
    sheet.getRange(col+"5").values = [[title + " · " + label]];
    sheet.getRange(col+"6").values = [[caption]];
    sheet.getRange(col+"6").format.columnWidth = 27;
  }
}
for (const [i, item] of checkpoints.entries()) {
  const row = 7 + i;
  sheet.getRange("B"+row+":E"+row).values = [[item.arm, item.step, item.entropy ?? "n/a", "W&B"]];
  for (const [j, counts] of item.counts.entries()) {
    if (counts == null) continue;
    const correct = column(firstCount + j*2) + row;
    const total = column(firstCount + j*2 + 1) + row;
    sheet.getRange(correct+":"+total).values = [counts];
    sheet.getRange(column(firstScore+j)+row).formulas = [[`=IF(${total}=0,"n.a.",${correct}/${total})`]];
  }
}
sheet.getRange("B2").format.rowHeight = 26;
sheet.getRange("B5").format.rowHeight = 22;
sheet.getRange("B6").format.rowHeight = 36;
sheet.getRange("B7:B"+lastRow).format.rowHeight = 38;
sheet.getRange("B6:"+lastCol+"6").format.wrapText = true;
sheet.getRange("B7:B"+lastRow).format.wrapText = true;
sheet.getRange("D7:D"+lastRow).setNumberFormat("0.00000");
sheet.getRange("F7:"+column(firstCount-1)+lastRow).setNumberFormat("0.00%");
book.recalculate();
await (await SpreadsheetFile.exportXlsx(book)).save(output);
