# Data licence and credits

This file covers the data in this folder, not the Python code.

## `summer_2020_2024.csv`

Licensed under
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
If you reuse it, credit the sources below, do not use it commercially, and share
any adapted version under the same licence.

It was built from:

| Source | Author | Used for | Licence |
|---|---|---|---|
| [Paris 2024 Olympic Summer Games](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games), downloaded from the copy in [simjoshi/Olympic_Data_Analysis](https://github.com/simjoshi/Olympic_Data_Analysis) | Petro Ivaniuk | 2024 medals, countries and some entries | CC BY-NC-SA 4.0 |
| [olympicAthletes](https://github.com/moderndive/olympicAthletes), based on [Olympedia](https://www.olympedia.org/) | Chester Ismay | 2020 and 2024 entry list | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Olympics-Dataset](https://github.com/KeithGalli/Olympics-Dataset), based on Olympedia | Keith Galli | 2020 team medals, countries, birth dates | MIT (notice below) |

**Changes made** (see `build_data.py`): kept Summer 2020 and 2024 only; restored
missing countries and medals; added events missing from the entry list; renamed
events to match earlier years; matched athletes to their earlier IDs; removed
rows without a country and duplicates.

The sources' authors do not endorse this project. Olympic results originate with
the International Olympic Committee, which may hold rights that these licences do
not cover.

## `../artifacts/`

The files in `artifacts/` are built from the data above together with
`athlete_events.csv`. The parts derived from `summer_2020_2024.csv` are shared
under the same CC BY-NC-SA 4.0 licence.

## `official_medals_2020_2024.csv`

Medal totals taken from [olympicAthletes](https://github.com/moderndive/olympicAthletes)
by Chester Ismay, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changed: kept Summer 2020 and 2024 and a subset of columns.

## MIT notice for Olympics-Dataset

```
MIT License

Copyright (c) 2024 Keith Galli

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
