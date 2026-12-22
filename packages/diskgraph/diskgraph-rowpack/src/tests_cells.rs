// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::tests_type_matrix::all_roundtrip_test_cases;
use crate::*;
use arrow_array::{ArrayRef, BooleanArray, StringArray};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::sync::Arc;

const NULL: CellRef<'static> = CellRef {
    tag: 0,
    bit: false,
    data: &[],
};

struct Table {
    hints: Vec<RowAccessHints>,
    values: Vec<Vec<ArrayRef>>,
    encoder: RowPackEncoder,
    decoder: RowPackDecoder,
}

impl Table {
    fn new() -> Self {
        let mut columns = vec![ColumnContext {
            name: "name".to_string(),
            logical_type: IngestedType::String,
            encoding: ColumnEncoding::String {
                encoding: StringEncoding::Dict {
                    values: vec![b"carol".to_vec()],
                },
            },
        }];
        let mut values: Vec<Vec<ArrayRef>> = vec![vec![
            Arc::new(StringArray::from(vec!["carol"])),
            Arc::new(StringArray::from(vec!["zed"])),
        ]];
        for flag in 0..8 {
            columns.push(ColumnContext {
                name: format!("flag{flag}"),
                logical_type: IngestedType::Bool,
                encoding: ColumnEncoding::Bool,
            });
            values.push(vec![
                Arc::new(BooleanArray::from(vec![true])),
                Arc::new(BooleanArray::from(vec![false])),
            ]);
        }
        let mut hints = vec![RowAccessHints::default(); columns.len()];
        for case in all_roundtrip_test_cases() {
            columns.push(ColumnContext {
                name: case.name.to_string(),
                logical_type: case.logical_type,
                encoding: case.encoding,
            });
            hints.push(case.hints);
            values.push(vec![case.array]);
        }
        let ctx = RowPackContext {
            version: ROWPACK_VERSION,
            columns,
            estimated_row_bytes: 0,
        };
        Self {
            hints,
            values,
            encoder: RowPackEncoder::new(ctx.clone()).unwrap(),
            decoder: RowPackDecoder::new(ctx).unwrap(),
        }
    }

    fn encode(&self, picks: &[usize]) -> Vec<u8> {
        let arrays: Vec<ArrayRef> = self
            .values
            .iter()
            .zip(picks)
            .map(|(values, &pick)| values[pick.saturating_sub(1)].clone())
            .collect();
        let nulls: Vec<bool> = picks.iter().map(|&pick| pick == 0).collect();
        let mut access = RowAccess::new(self.hints.clone(), RowAccessStats::default());
        access.set_cols(&arrays);
        access.set_row(0);
        let (mut tags, mut bools, mut data) = (Vec::new(), Vec::new(), Vec::new());
        self.encoder
            .encode_row_observed(
                &mut access,
                &mut tags,
                &mut bools,
                &mut data,
                &mut Vec::new(),
                &vec![Vec::new(); picks.len()],
                None,
                Some(&nulls),
                &mut NoOpObserver,
            )
            .unwrap();
        [tags, bools, data].concat()
    }

    fn full_row(&self) -> Vec<u8> {
        self.encode(&vec![1; self.values.len()])
    }

    fn column_rows(&self, column: usize) -> Vec<Vec<u8>> {
        (0..=self.values[column].len())
            .map(|pick| {
                let mut picks = vec![0; self.values.len()];
                picks[column] = pick;
                self.encode(&picks)
            })
            .collect()
    }

    fn cell<'a>(&self, row: &'a [u8], column: usize) -> CellRef<'a> {
        let mut cells = Vec::new();
        self.decoder.row_cells(row, &[column], &mut cells).unwrap();
        cells[0]
    }

    fn block(&self, column: usize, cells: &[CellRef]) -> Vec<u8> {
        let mut block = Vec::new();
        self.decoder.write_cells(column, cells, &mut block).unwrap();
        block
    }

    fn check_splice(&self, a: &[usize], b: &[usize], columns: &[usize]) {
        let (base, other) = (self.encode(a), self.encode(b));
        let mut cells = Vec::new();
        let bools = self.decoder.row_cells(&other, columns, &mut cells).unwrap();
        let columns_b = self.decoder.context().columns.iter().zip(b);
        let set = columns_b
            .filter(|(col, pick)| matches!(col.encoding, ColumnEncoding::Bool) && **pick != 0);
        assert_eq!(bools, set.count());
        let cells: Vec<(usize, CellRef)> = columns.iter().copied().zip(cells).collect();
        let mut out = vec![7];
        self.decoder.splice_row(&base, &cells, &mut out).unwrap();
        let mut mixed = a.to_vec();
        for &column in columns {
            mixed[column] = b[column];
        }
        let fresh = [vec![7], self.encode(&mixed)].concat();
        assert_eq!(out, fresh, "columns {columns:?} of {b:?} into {a:?}");
    }
}

fn error<T: std::fmt::Debug>(result: Result<T>) -> String {
    result.unwrap_err().to_string()
}

#[test]
fn splice_row_equals_a_fresh_encode() {
    let table = Table::new();
    let width = table.values.len();
    let lens: Vec<usize> = table.values.iter().map(Vec::len).collect();
    let rows = [vec![0; width], vec![1; width], lens.clone()];
    for a in &rows {
        for b in rows.iter().filter(|b| *b != a) {
            for i in 0..width {
                table.check_splice(a, b, &[i]);
                for j in i + 1..width {
                    table.check_splice(a, b, &[i, j]);
                }
            }
        }
    }
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..50 {
        let mut pick = |len: &usize| rng.gen_range(0..=*len);
        let a: Vec<usize> = lens.iter().map(&mut pick).collect();
        let b: Vec<usize> = lens.iter().map(&mut pick).collect();
        let columns: Vec<usize> = (0..width).filter(|_| rng.gen_bool(0.5)).collect();
        table.check_splice(&a, &b, &columns);
    }
}

#[test]
fn cells_round_trip_through_a_value_block() {
    let table = Table::new();
    let decoder = &table.decoder;
    for (column, values) in table.values.iter().enumerate() {
        let rows = table.column_rows(column);
        let candidates: Vec<CellRef> = rows.iter().map(|row| table.cell(row, column)).collect();
        let col = &decoder.context().columns[column];
        let is_bool = matches!(col.encoding, ColumnEncoding::Bool);
        for count in [1, 3, 4, 5, 9, 13] {
            let pick = |i: usize| if i % 3 == 1 { 0 } else { 1 + i % values.len() };
            let cells: Vec<CellRef> = (0..count).map(|i| candidates[pick(i)]).collect();
            let mut block = table.block(column, &cells);
            let set = cells.iter().filter(|cell| cell.tag != 0).count();
            let bits = if is_bool { set.div_ceil(8) } else { 0 };
            let data: usize = cells.iter().map(|cell| cell.data.len()).sum();
            let len = count.div_ceil(4) + bits + data;
            assert_eq!(block.len(), len);
            block.extend_from_slice(&[0xFF; 3]);
            for (index, cell) in cells.iter().enumerate() {
                let found = decoder.block_cell(column, &block, count, index);
                assert_eq!(found.unwrap(), (Some(*cell), len));
            }
            let end = decoder.block_cell(column, &block, count, count);
            assert_eq!(end.unwrap(), (None, len));
        }
    }
    let name = table.column_rows(0);
    let [null, carol, zed] = [0, 1, 2].map(|pick| table.cell(&name[pick], 0));
    let name_block = [0x12, 3, b'z', b'e', b'd', 0];
    assert_eq!(table.block(0, &[zed, null, carol]), name_block);
    let flag = table.column_rows(1);
    let [null, yes, no] = [0, 1, 2].map(|pick| table.cell(&flag[pick], 1));
    assert_eq!(table.block(1, &[yes, null, no]), [0x11, 0x01]);
}

#[test]
fn splice_row_refuses_an_empty_base() {
    let table = Table::new();
    let result = table.decoder.splice_row(&[], &[(0, NULL)], &mut Vec::new());
    assert_eq!(error(result), "rowpack splice base is empty");
}

#[test]
fn splice_row_checks_a_truncated_base_up_to_the_last_cell() {
    let table = Table::new();
    let decoder = &table.decoder;
    let width = table.values.len();
    let row = table.full_row();
    let cells = [(width - 1, NULL)];
    let splice = |len: usize| error(decoder.splice_row(&row[..len], &cells, &mut Vec::new()));
    let tags = width.div_ceil(4);
    assert_eq!(splice(tags - 1), "rowpack bitstream truncated");
    assert_eq!(splice(tags + 1), "rowpack bitstream truncated");
    assert!(splice(row.len() - 1).contains("truncated"));
    let tail = decoder.splice_row(&row[..row.len() - 1], &[(0, NULL)], &mut Vec::new());
    assert!(tail.is_ok());
}

#[test]
fn cells_refuse_columns_out_of_order() {
    let table = Table::new();
    let decoder = &table.decoder;
    let row = table.full_row();
    for columns in [[2, 1], [1, 1]] {
        let cells = columns.map(|column| (column, NULL));
        let errors = [
            error(decoder.splice_row(&row, &cells, &mut Vec::new())),
            error(decoder.row_cells(&row, &columns, &mut Vec::new())),
        ];
        assert_eq!(errors, ["rowpack cell columns out of order"; 2]);
    }
}

#[test]
fn cells_refuse_a_column_out_of_range() {
    let table = Table::new();
    let decoder = &table.decoder;
    let width = table.values.len();
    let row = table.full_row();
    let errors = [
        error(decoder.splice_row(&row, &[(width, NULL)], &mut Vec::new())),
        error(decoder.write_cells(width, &[NULL], &mut Vec::new())),
        error(decoder.block_cell(width, &[0], 1, 0)),
    ];
    assert_eq!(errors, ["rowpack column index out of range"; 3]);
}

#[test]
fn splice_row_refuses_tag_3() {
    let table = Table::new();
    let row = table.full_row();
    let cells = [(0, CellRef { tag: 3, ..NULL })];
    let result = table.decoder.splice_row(&row, &cells, &mut Vec::new());
    assert_eq!(error(result), "rowpack invalid tag 3");
}

#[test]
fn write_cells_and_next_cell_refuse_tag_3() {
    let table = Table::new();
    let bad_cell = CellRef { tag: 3, ..NULL };
    let mut out = Vec::new();
    assert_eq!(
        error(table.decoder.write_cells(0, &[bad_cell], &mut out)),
        "rowpack invalid tag 3"
    );
    assert!(out.is_empty());

    // A block containing a reserved tag 3 in bits 0..2 must be rejected by next_cell.
    assert_eq!(
        error(table.decoder.block_cell(0, &[0b0000_0011], 1, 0)),
        "rowpack invalid tag 3"
    );
}

#[test]
fn read_varint_rejects_10th_byte_overflow() {
    // u64::MAX encodes to 9 bytes of 0xff followed by 0x01.
    let mut max_buf = Vec::new();
    write_varint(u64::MAX, &mut max_buf);
    let mut slice = max_buf.as_slice();
    assert_eq!(read_varint(&mut slice).unwrap(), u64::MAX);
    assert!(slice.is_empty());

    // 10th byte with value >= 2 overflows u64 (sets bits 64..69).
    for bad_last in [0x02u8, 0x03, 0x7f, 0x80, 0xff] {
        let bad = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, bad_last];
        let mut s = bad.as_slice();
        let err = read_varint(&mut s).unwrap_err().to_string();
        assert!(err.contains("overflow"), "last={bad_last:#x}: {err}");
    }
}
