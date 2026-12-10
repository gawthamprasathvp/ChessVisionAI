# ChessVision AI — Dataset Inspection Report

- **Dataset Path:** `D:\Chess\data\kaggle-chess-positions`
- **Directories Found:** `{'train': 6396}`
- **Official `test/` Split Present:** `False`
- **Total Images Found:** 6,396
- **Valid Decodable Images:** 6,396 (Corrupt: 0)
- **Valid FEN Filenames:** 6,396 (Invalid: 0)
- **Resolutions:** `{'400x400x3': 6396}`
- **Unique Image Hashes (SHA256):** 6,396 (Duplicate groups: 0)
- **Unique FEN Positions:** 6,396 (Duplicate FEN groups: 0)
- **Chess-Rule Plausible Boards (both kings, no back-rank pawns):** 6,396 / 6,396
- **Pieces per Board:** min=5, max=15, mean=10.74
- **Estimated Board Style Clusters:** 28

## Square Class Distribution

| Class ID | Class Name | Count | Percentage |
|---:|---|---:|---:|
| 0 | empty | 340,671 | 83.22% |
| 1 | white_pawn | 6,007 | 1.47% |
| 2 | white_knight | 6,896 | 1.68% |
| 3 | white_bishop | 6,705 | 1.64% |
| 4 | white_rook | 6,738 | 1.65% |
| 5 | white_queen | 3,444 | 0.84% |
| 6 | white_king | 6,396 | 1.56% |
| 7 | black_pawn | 5,944 | 1.45% |
| 8 | black_knight | 5,716 | 1.40% |
| 9 | black_bishop | 5,964 | 1.46% |
| 10 | black_rook | 5,580 | 1.36% |
| 11 | black_queen | 2,887 | 0.71% |
| 12 | black_king | 6,396 | 1.56% |

## Top Board Style Clusters (Median Empty Light/Dark RGB)

| Cluster | Boards | Light Square RGB | Dark Square RGB |
|---:|---:|---|---|
| 1 | 272 | [236.0, 201.0, 161.0] | [212.0, 163.0, 107.0] |
| 9 | 254 | [162.1, 162.1, 162.1] | [171.1, 141.7, 111.9] |
| 21 | 249 | [220.6, 214.6, 183.3] | [189.4, 166.5, 112.2] |
| 23 | 248 | [241.0, 215.0, 190.0] | [187.0, 84.0, 69.0] |
| 25 | 245 | [219.9, 202.0, 189.9] | [197.0, 171.2, 154.0] |
| 17 | 244 | [241.0, 217.0, 183.0] | [183.0, 135.0, 99.0] |
| 19 | 240 | [221.6, 230.1, 232.0] | [156.5, 162.6, 162.6] |
| 26 | 238 | [190.3, 159.7, 128.4] | [119.5, 84.6, 62.3] |
| 16 | 236 | [253.0, 226.0, 179.0] | [210.0, 139.0, 25.0] |
| 20 | 235 | [239.0, 239.0, 239.0] | [135.0, 119.0, 182.0] |
| 2 | 233 | [209.0, 206.0, 199.0] | [181.6, 180.6, 175.6] |
| 13 | 230 | [233.0, 194.0, 156.0] | [121.4, 68.3, 41.5] |
| 15 | 230 | [234.0, 233.0, 212.0] | [76.0, 113.0, 155.0] |
| 8 | 228 | [216.0, 224.0, 233.7] | [121.7, 155.0, 178.0] |
| 24 | 227 | [238.0, 238.0, 212.0] | [119.0, 149.0, 85.0] |