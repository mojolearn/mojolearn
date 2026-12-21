# Moving from 0.9.1 to 0.9.2

| 0.9.1 name or behaviour | 0.9.2 name or behaviour | What to change |
|---|---|---|
| `adapters.single_cell.name_positions(mask=...)` takes uint8 0 / 1 only | it takes a boolean array too | nothing; drop any conversion of a boolean mask to uint8 |
| R: `name_positions` with a logical mask holding NA reads NA as false (with a warning) | the NA is refused in words | replace NA in the mask first |
| R `sce_run`: an optional statistic the fit did not make is written to `rowData` as an empty column | nothing is written | read the column only when it is present |
