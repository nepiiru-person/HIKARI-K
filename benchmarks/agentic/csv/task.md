# Task: CSV line parser

`textkit.parse_csv_line(line)` parses one RFC-4180-style CSV line and returns a
list of fields. It must support quoted fields containing commas and doubled
quotes (`""` inside a quoted field means one quote). Do not use the stdlib `csv`
module for this task; implement it.

Run the tests, fix the parser, and finish when pytest passes.
Do not modify the tests.
