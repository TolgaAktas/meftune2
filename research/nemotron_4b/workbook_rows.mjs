import fs from "node:fs/promises";
import {Workbook, SpreadsheetFile} from "@oai/artifact-tool";
const [input, output] = process.argv.slice(2);
const changes = JSON.parse(await fs.readFile(input, "utf8"));
const book = Workbook.create();
for (const name of ["Evaluations", "Training"]) book.worksheets.add(name);
for (const change of changes) {
  const sheet = book.worksheets.getItem(change.sheet);
  const n = change.row;
  sheet.getRange("B"+n).write([change.values]);
  if (change.sheet === "Evaluations") {
    sheet.getRange("I"+n).formulas = [[`=IF(H${n}=0,"n.a.",G${n}/H${n})`]];
    sheet.getRange("L"+n+":N"+n).values = [[change.entropy ?? "n/a", change.step, change.checkpoint]];
  }
}
book.recalculate();
await (await SpreadsheetFile.exportXlsx(book)).save(output);
