// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    key_from_access_into_buf, BitWriter, NodeBatcher, NodeWriteMessage, OutputSink,
    RowPackRowLens,
};
use crate::graph_config::{ColumnSpec, DataSource, IngestedType};
use arrow_array::{ArrayRef, Decimal128Array, Decimal256Array, Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use diskgraph_rowpack::{BinaryStringHint, RowAccess, RowAccessHints, RowAccessStats};
use std::collections::HashSet;
use std::io::Read;
use std::sync::Arc;

#[test]
fn node_batcher_accepts_rows_larger_than_u16() {
    let (sender, _receiver) = std::sync::mpsc::sync_channel::<NodeWriteMessage>(1);
    let mut batcher = NodeBatcher::new(
        Arc::<str>::from("nodes"),
        Arc::new(Vec::new()),
        false,
        1,
        usize::MAX,
        Arc::new(vec![sender]),
        Arc::new(std::sync::Mutex::new(None)),
        false,
        false,
        false,
    );
    let row_len = usize::from(u16::MAX) + 1;
    let data = vec![0; row_len];

    batcher
        .push_encoded_node(
            0,
            RowPackRowLens {
                tag_bytes: 0,
                bool_bytes: 0,
                data_bytes: row_len,
            },
            &[],
            &[],
            &data,
        )
        .unwrap();
}

#[test]
fn test_negative_int64_key() {
    let col = ColumnSpec {
        source_name: None,
        name: "id".to_string(),
        source_dtype: None,
        ingested_dtype: IngestedType::Int64,
        fixed_len: None,
        timestamp_format: None,
        timestamp_unit: None,
        precision: None,
        scale: None,
        semantic_type: None,
        multicategorical_delimiter: None,
    };

    let val: i64 = -1;
    let array = Int64Array::from(vec![val]);
    let arrays: Vec<ArrayRef> = vec![Arc::new(array)];

    let stats = RowAccessStats::default();
    let hints = vec![RowAccessHints {
        timestamp_format: None,
        timestamp_unit: None,
        decimal_scale: None,
        binary_string_hint: BinaryStringHint::Utf8,
        multicategorical_delimiter: None,
        column_name: None,
    }];

    let mut access = RowAccess::new(hints, stats);
    access.set_cols(&arrays);
    access.set_row(0);

    let mut key_buf = Vec::new();
    key_from_access_into_buf(&mut access, 0, &col, &col.ingested_dtype, &mut key_buf).unwrap();

    let expected = (val as u64).to_le_bytes();
    assert_eq!(key_buf, expected);
}

#[test]
fn test_negative_decimal128_key() {
    let col = ColumnSpec {
        source_name: None,
        name: "id".to_string(),
        source_dtype: None,
        ingested_dtype: IngestedType::Decimal128,
        fixed_len: None,
        timestamp_format: None,
        timestamp_unit: None,
        precision: Some(38),
        scale: Some(0),
        semantic_type: None,
        multicategorical_delimiter: None,
    };

    let val: i128 = -1;
    let array = Decimal128Array::from_iter_values([val])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let arrays: Vec<ArrayRef> = vec![Arc::new(array)];

    let stats = RowAccessStats::default();
    let hints = vec![RowAccessHints {
        timestamp_format: None,
        timestamp_unit: None,
        decimal_scale: Some(0),
        binary_string_hint: BinaryStringHint::Utf8,
        multicategorical_delimiter: None,
        column_name: None,
    }];

    let mut access = RowAccess::new(hints, stats);
    access.set_cols(&arrays);
    access.set_row(0);

    let mut key_buf = Vec::new();
    key_from_access_into_buf(&mut access, 0, &col, &col.ingested_dtype, &mut key_buf).unwrap();

    let expected = (val as i64 as u64).to_le_bytes();
    assert_eq!(key_buf, expected);
}

#[test]
fn test_decimal256_key_as_string() {
    let col = ColumnSpec {
        source_name: None,
        name: "id".to_string(),
        source_dtype: None,
        ingested_dtype: IngestedType::Decimal256,
        fixed_len: None,
        timestamp_format: None,
        timestamp_unit: None,
        precision: Some(76),
        scale: Some(2),
        semantic_type: None,
        multicategorical_delimiter: None,
    };

    let val = arrow_buffer::i256::from_i128(-1234500);
    let array = Decimal256Array::from_iter_values([val])
        .with_precision_and_scale(76, 2)
        .unwrap();
    let arrays: Vec<ArrayRef> = vec![Arc::new(array)];

    let stats = RowAccessStats::default();
    let hints = vec![RowAccessHints {
        timestamp_format: None,
        timestamp_unit: None,
        decimal_scale: Some(2),
        binary_string_hint: BinaryStringHint::Utf8,
        multicategorical_delimiter: None,
        column_name: None,
    }];

    let mut access = RowAccess::new(hints, stats);
    access.set_cols(&arrays);
    access.set_row(0);

    let mut key_buf = Vec::new();
    key_from_access_into_buf(&mut access, 0, &col, &col.ingested_dtype, &mut key_buf).unwrap();

    let expected = b"-12345".to_vec();
    assert_eq!(key_buf, expected);
}

#[test]
fn test_bitwriter_packing() -> anyhow::Result<()> {
    let tmp = tempfile::NamedTempFile::new()?;
    let path = tmp.path().to_path_buf();

    let file = std::fs::File::create(&path)?;
    let sink = OutputSink::Local { file, tee: None };
    let mut bw = BitWriter::new(sink);

    bw.append_bits(&[0x0F], 4)?;
    bw.append_bits(&[0x0A], 4)?;

    bw.finish()?;

    let mut content = Vec::new();
    std::fs::File::open(&path)?.read_to_end(&mut content)?;

    assert_eq!(content, vec![0xAF]);
    Ok(())
}

use crate::errors::{KeyParseError, KeyParseResult};
use crate::graph_config::{TableSpec, TimestampUnit};
use crate::{TimestampEncodingKind, TimestampEncodingSpec};
use arrow_array::{BinaryArray, StringArray};
use chrono::NaiveDate;
use std::sync::atomic::AtomicU64;

// Helper from lib.rs
fn parse_uuid_bytes(bytes: &[u8]) -> KeyParseResult<[u8; 16]> {
    if bytes.len() != 16 {
        return Err(KeyParseError::InvalidUuid);
    }
    let mut out = [0u8; 16];
    out.copy_from_slice(bytes);
    Ok(out)
}

// Tests moved from lib.rs

#[test]
fn parse_uuid_string_formats() {
    let raw = "00112233445566778899aabbccddeeff";
    let dashed = "00112233-4455-6677-8899-aabbccddeeff";
    let expected = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    use crate::parse_uuid_string;
    assert_eq!(parse_uuid_string(raw.as_bytes()).unwrap(), expected);
    assert_eq!(parse_uuid_string(dashed.as_bytes()).unwrap(), expected);
}

#[test]
fn parse_uuid256_string_formats() {
    let raw = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let expected: [u8; 32] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
        0xee, 0xff,
    ];
    use crate::parse_uuid256_string;
    assert_eq!(parse_uuid256_string(raw.as_bytes()).unwrap(), expected);
}

#[test]
fn parse_ip_string_formats() {
    let v4 = "192.168.1.2";
    let v6 = "2001:db8::1";
    let v4_expected = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 168, 1, 2];
    let v6_expected = [0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
    use crate::parse_ip_string;
    assert_eq!(parse_ip_string(v4.as_bytes()).unwrap(), v4_expected);
    assert_eq!(parse_ip_string(v6.as_bytes()).unwrap(), v6_expected);
}

#[test]
fn parse_uuid_bytes_requires_len_16() {
    assert!(parse_uuid_bytes(&[0u8; 15]).is_err());
    assert!(parse_uuid_bytes(&[0u8; 17]).is_err());
    assert!(parse_uuid_bytes(&[0u8; 16]).is_ok());
}

fn single_col_table(ingested: IngestedType) -> TableSpec {
    TableSpec {
        name: "sample".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "id".to_string(),
            ingested_dtype: ingested,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: None,
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: None,
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    }
}

#[test]
fn source_batch_rejects_decimal_outside_int64_contract() {
    let table = single_col_table(IngestedType::Int64);
    let values = Decimal128Array::from(vec![i128::from(i64::MAX) + 1])
        .with_precision_and_scale(38, 0)
        .unwrap();
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new(
            "id",
            DataType::Decimal128(38, 0),
            true,
        )])),
        vec![Arc::new(values)],
    )
    .unwrap();

    let error =
        super::validate_source_batch_values(&table, &batch, &HashSet::new()).unwrap_err();

    assert!(error.to_string().contains("signed 64-bit integer range"));
}

fn with_access(table: &TableSpec, cols: Vec<ArrayRef>, f: impl FnOnce(&mut RowAccess<'_>)) {
    let trimmed = std::sync::Arc::new(AtomicU64::new(0));
    use crate::build_row_access_hints;
    let hints = build_row_access_hints(table);
    let stats = RowAccessStats::new(Some(trimmed.as_ref()));
    let mut access = RowAccess::new(hints, stats);
    access.set_cols(&cols);
    access.set_row(0);
    f(&mut access);
}

fn days_from_secs(secs: i64) -> i32 {
    secs.div_euclid(86_400) as i32
}

#[test]
fn access_uuid_from_uuid_string_source() {
    let table = single_col_table(IngestedType::Uuid);
    let text = "00112233445566778899aabbccddeeff";
    let cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![text]))];
    use crate::parse_uuid_string;
    let expected = parse_uuid_string(text.as_bytes()).unwrap();
    with_access(&table, cols, |access| {
        let uuid = access.get_uuid(0).unwrap().unwrap();
        assert_eq!(uuid, expected);
    });
}

#[test]
fn access_uuid_from_string_to_uuid() {
    let table = single_col_table(IngestedType::Uuid);
    let text = "00112233445566778899aabbccddeeff";
    let cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![text]))];
    use crate::parse_uuid_string;
    let expected = parse_uuid_string(text.as_bytes()).unwrap();
    with_access(&table, cols, |access| {
        let uuid = access.get_uuid(0).unwrap().unwrap();
        assert_eq!(uuid, expected);
    });
}

#[test]
fn access_uuid256_from_string_to_uuid256() {
    let table = single_col_table(IngestedType::Uuid256);
    let text = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![text]))];
    use crate::parse_uuid256_string;
    let expected = parse_uuid256_string(text.as_bytes()).unwrap();
    with_access(&table, cols, |access| {
        let uuid = access.get_uuid256(0).unwrap().unwrap();
        assert_eq!(uuid, expected);
    });
}

#[test]
fn access_ip_from_ip_string_source() {
    let table = single_col_table(IngestedType::Ip);
    let text = "192.168.1.2";
    let cols: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![text]))];
    use crate::parse_ip_string;
    let expected = parse_ip_string(text.as_bytes()).unwrap();
    with_access(&table, cols, |access| {
        let ip = access.get_ip(0).unwrap().unwrap();
        assert_eq!(ip, expected);
    });
}

#[test]
fn convert_string_timestamp_to_rowpack_timestamp() {
    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "created_at".to_string(),
            ingested_dtype: IngestedType::Timestamp,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: None,
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: None,
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };
    let arr = StringArray::from(vec!["2020-01-02T03:04:05Z"]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let secs = access.get_timestamp(0).unwrap().unwrap();
        assert_eq!(secs, 1_577_934_245);
    });
}

#[test]
fn convert_int_timestamp_with_unit() {
    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "created_at".to_string(),
            ingested_dtype: IngestedType::Timestamp,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: None,
            timestamp_unit: Some(TimestampUnit::Millis),
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: None,
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };
    let arr = Int64Array::from(vec![1_500_000_i64]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let secs = access.get_timestamp(0).unwrap().unwrap();
        assert_eq!(secs, 1500);
    });
}

#[test]
fn encode_timestamp_int8() {
    let encoding = TimestampEncodingSpec {
        kind: TimestampEncodingKind::Int8,
        anchor: 0,
        step: 1,
    };
    use crate::{encode_timestamp_value, ordered_signed_to_u64};
    let encoded = encode_timestamp_value(Some(10), &encoding);
    assert_eq!(encoded, ordered_signed_to_u64(10, 8));
    let encoded_neg = encode_timestamp_value(Some(-1), &encoding);
    assert_eq!(encoded_neg, ordered_signed_to_u64(-1, 8));
    let encoded_clamp = encode_timestamp_value(Some(1000), &encoding);
    assert_eq!(encoded_clamp, ordered_signed_to_u64(i8::MAX as i64, 8));
}

#[test]
fn far_future_date32_edge_keys_sort_after_2037_in_every_clock() {
    use crate::{
        encode_timestamp_value, time_spec_to_encoding, timestamp_width_bits,
        SortKeyComponentBatcher, SortKeyComponentEncoder, SortKeyComponentKind,
    };
    use diskgraph_core::time::{convert_trunc, TimeUnit};
    let year_9999: ArrayRef = Arc::new(arrow_array::Date32Array::from(vec![2_932_896]));
    let spec = crate::graph_config::TimeSpec {
        table: "events".into(),
        column: "at".into(),
        bitwidth: None,
        anchor_time: None,
        unit: "seconds".into(),
    };
    for clock in TimeUnit::INDEX_CLOCKS {
        let mut access = RowAccess::new(vec![RowAccessHints::default()], RowAccessStats::new(None))
            .with_clock(clock);
        access.set_cols(std::slice::from_ref(&year_9999));
        let encoding = time_spec_to_encoding(&spec, clock);
        let width = timestamp_width_bits(&encoding.kind) / 8;
        let year_2037 = convert_trunc(24_472, TimeUnit::Days, clock);
        let key_2037 = encode_timestamp_value(Some(year_2037), &encoding);
        let mut batcher = SortKeyComponentBatcher::new(
            Arc::from("events"),
            SortKeyComponentKind::Timestamp,
            width,
            SortKeyComponentEncoder::Timestamp {
                column_idx: 0,
                encoding,
            },
            1,
        );
        batcher.push_row(0, &mut access).unwrap();
        let mut key = [0u8; 8];
        key[..usize::from(width)].copy_from_slice(&batcher.buffers[0]);
        assert!(u64::from_le_bytes(key) > key_2037, "{clock:?}");
    }
}

#[test]
fn convert_string_date_to_rowpack_date() {
    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "created_date".to_string(),
            ingested_dtype: IngestedType::Date,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: Some("%Y-%m-%d".to_string()),
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: None,
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };
    let arr = StringArray::from(vec!["2024-02-03"]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let days = access.get_date(0).unwrap().unwrap();
        let expected = days_from_secs(
            NaiveDate::from_ymd_opt(2024, 2, 3)
                .unwrap()
                .and_hms_opt(0, 0, 0)
                .unwrap()
                .and_utc()
                .timestamp(),
        );
        assert_eq!(days, expected);
    });
}

#[test]
fn convert_numeric_to_string_for_rowpack() {
    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "id".to_string(),
            ingested_dtype: IngestedType::String,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: None,
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: None,
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };
    let arr = Int64Array::from(vec![42_i64]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let value = access
            .with_string(0, |v| Ok(v.to_string()))
            .unwrap()
            .unwrap();
        assert_eq!(value, "42");
    });
}

#[test]
fn convert_bytes_to_int_for_rowpack() {
    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "id".to_string(),
            ingested_dtype: IngestedType::Int32,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: None,
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: None,
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };
    let arr = BinaryArray::from(vec![b"123".as_slice()]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let value = access.get_int32(0).unwrap().unwrap();
        assert_eq!(value, 123);
    });
}

#[test]
fn pk_map_estimate_scales_with_rows() {
    use crate::mapping::KeyType;
    use crate::scratch::estimate_pk_map_bytes;
    let small = estimate_pk_map_bytes(1_000, KeyType::Int64, 0);
    let large = estimate_pk_map_bytes(2_000, KeyType::Int64, 0);
    assert!(large > small);
}

#[test]
fn pk_map_estimate_varbytes_respects_avg_len() {
    use crate::mapping::KeyType;
    use crate::scratch::estimate_pk_map_bytes;
    let small = estimate_pk_map_bytes(10_000, KeyType::VarBytes, 8);
    let large = estimate_pk_map_bytes(10_000, KeyType::VarBytes, 64);
    assert!(large > small);
}

#[test]
fn shard_assignment_consistent_for_same_pk() {
    // Verifies that same PK bytes always produce the same shard, enabling per-shard deduplication.
    use crate::shard_for_key;
    use std::collections::HashMap;

    let num_shards = 100;
    let num_unique_pks = 100_000;
    let num_rows = 500_000; // 5x rows to PKs guarantees duplicates

    // Simple xorshift PRNG for deterministic test
    let mut state: u64 = 12345;
    let mut next_rand = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let mut pk_to_shard: HashMap<String, usize> = HashMap::new();
    let mut inconsistencies = 0;

    for _ in 0..num_rows {
        let pk_num = next_rand() % num_unique_pks;
        let pk = format!("PK_{:07}", pk_num);
        let shard = shard_for_key(pk.as_bytes(), num_shards);

        if let Some(&prev_shard) = pk_to_shard.get(&pk) {
            if prev_shard != shard {
                inconsistencies += 1;
            }
        } else {
            pk_to_shard.insert(pk, shard);
        }
    }

    assert_eq!(inconsistencies, 0, "Same PK must always map to same shard");
    assert!(
        pk_to_shard.len() > 1,
        "Test should have multiple unique PKs"
    );

    // Verify shards are reasonably distributed (not all in one shard)
    let mut shard_counts = vec![0usize; num_shards];
    for &shard in pk_to_shard.values() {
        shard_counts[shard] += 1;
    }
    let non_empty_shards = shard_counts.iter().filter(|&&c| c > 0).count();
    assert!(
        non_empty_shards > num_shards / 2,
        "PKs should distribute across shards"
    );
}

// ---------------------------------------------------------------------------
// Integration: Int32 YYYYMMDD → get_timestamp via timestamp_format
// ---------------------------------------------------------------------------

#[test]
fn int32_yyyymmdd_create_time_via_format() {
    use crate::graph_config::{SemanticType, TableSpec};
    use arrow_array::Int32Array;

    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "event_date".to_string(),
            ingested_dtype: IngestedType::Int32,
            source_dtype: Some("int".to_string()),
            fixed_len: None,
            timestamp_format: Some("%Y%m%d".to_string()),
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: Some(SemanticType::Timestamp),
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: Some("event_date".to_string()),
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };

    let arr = Int32Array::from(vec![20240301]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let secs = access.get_timestamp(0).unwrap().unwrap();
        let expected = NaiveDate::from_ymd_opt(2024, 3, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp();
        assert_eq!(
            secs, expected,
            "Int32 YYYYMMDD should parse via format hint"
        );
    });
}

#[test]
fn int32_epoch_secs_no_format_unchanged() {
    use arrow_array::Int32Array;

    let table = TableSpec {
        name: "events".to_string(),
        columns: vec![ColumnSpec {
            source_name: None,
            name: "ts".to_string(),
            ingested_dtype: IngestedType::Int32,
            source_dtype: None,
            fixed_len: None,
            timestamp_format: None,
            timestamp_unit: None,
            precision: None,
            scale: None,
            semantic_type: None,
            multicategorical_delimiter: None,
        }],
        primary_key: None,
        create_time: Some("ts".to_string()),
        end_time: None,
        weight: None,
        edge_table: None,
        rowpack: None,
        source: DataSource::Parquet { paths: vec![] },
        source_size: None,
        fkeys: Vec::new(),
        data_version: None,
        kumo_connector_id: None,
        kumo_source_table_name: None,
        group_by_timestamp: false,
    };

    // Normal epoch seconds — no format hint, should pass through as-is
    let epoch = 1709251200i32; // 2024-03-01 00:00:00 UTC
    let arr = Int32Array::from(vec![epoch]);
    let cols: Vec<ArrayRef> = vec![Arc::new(arr)];
    with_access(&table, cols, |access| {
        let secs = access.get_timestamp(0).unwrap().unwrap();
        assert_eq!(
            secs, epoch as i64,
            "Epoch seconds should pass through unchanged"
        );
    });
}

#[test]
fn shard_routing_matches_golden_values() {
    // Ingest places every node on shard `gxhash(key) % num_shards` and the
    // index looks it up again with its own `shard_for_key`, so both functions
    // must keep returning these values for indexes already on disk. With
    // `usize::MAX` shards the modulo keeps the whole 64-bit hash, so any
    // change in gxhash or `GXHASH_SHARD_SEED` shows up. Do not update these
    // values to make a dependency or toolchain bump pass.
    use crate::mapping::Key;
    use diskgraph_index::pkmap::{shard_for_key as index_shard_for_key, Key as IndexKey};

    fn bytes(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(31).wrapping_add(7))
            .collect()
    }
    let mut ip = [0_u8; 16];
    ip[10..].copy_from_slice(&[0xff, 0xff, 192, 168, 1, 1]);

    // The VarBytes lengths reach gxhash's empty, single-vector (1-16 bytes),
    // 17-32, 33-48 and over 64 byte paths.
    let cases: [(&str, Key, IndexKey, usize); 10] = [
        (
            "Int64 0",
            Key::Int(0),
            IndexKey::Int(0),
            0x1f40_2975_bb21_b447,
        ),
        (
            "Int64",
            Key::Int(0x0123_4567_89ab_cdef),
            IndexKey::Int(0x0123_4567_89ab_cdef),
            0xcd4f_1579_a97c_b6c1,
        ),
        (
            "Uuid",
            Key::Uuid([0xa5; 16]),
            IndexKey::Uuid([0xa5; 16]),
            0x5bf4_4b62_941c_c339,
        ),
        ("Ip", Key::Ip(ip), IndexKey::Ip(ip), 0xe1e9_bf31_76ec_1705),
        (
            "Uuid256",
            Key::Uuid256([0x5a; 32]),
            IndexKey::Uuid256([0x5a; 32]),
            0x683b_a8b4_0892_a41e,
        ),
        (
            "0 bytes",
            Key::Bytes(bytes(0)),
            IndexKey::Bytes(bytes(0)),
            0x597e_4309_a91b_9d84,
        ),
        (
            "10 bytes",
            Key::Bytes(b"PK_0000001".to_vec()),
            IndexKey::Bytes(b"PK_0000001".to_vec()),
            0x484b_da8d_fc0f_0da2,
        ),
        (
            "20 bytes",
            Key::Bytes(bytes(20)),
            IndexKey::Bytes(bytes(20)),
            0x4091_0ac9_91d0_0fe4,
        ),
        (
            "40 bytes",
            Key::Bytes(bytes(40)),
            IndexKey::Bytes(bytes(40)),
            0xd8f9_15d3_a218_dfd0,
        ),
        (
            "200 bytes",
            Key::Bytes(bytes(200)),
            IndexKey::Bytes(bytes(200)),
            0x85fc_2077_5d3d_13f0,
        ),
    ];
    let mut buf = Vec::new();
    let mut mismatches = Vec::new();
    for (name, key, index_key, want) in cases {
        let ingest = super::shard_for_key_from_key(&key, &mut buf, usize::MAX).unwrap();
        let index = index_shard_for_key(&index_key, usize::MAX);
        if ingest != want || index != want {
            mismatches.push(format!(
                "{name}: ingest {ingest:#018x}, index {index:#018x}, want {want:#018x}"
            ));
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn indexed_time_range_accepts_production_encoded_in_window_rows() {
    use diskgraph_core::metadata::{
        EdgeSortKeyMetadata, EdgeSortKeyTimestampEncoding, EdgeSortKeyTimestampKind,
        EdgeSortKeyTimestampMetadata, EdgeSortKeyWeightEncoding, EdgeSortKeyWeightKind,
        EdgeSortKeyWeightMetadata,
    };
    use diskgraph_core::indexed_time_range::{unclipped_bucket_end, IndexedTimeRange};

    for (bits, kind, metadata_kind) in [
        (8, TimestampEncodingKind::Int8, EdgeSortKeyTimestampKind::Int8),
        (
            16,
            TimestampEncodingKind::Int16,
            EdgeSortKeyTimestampKind::Int16,
        ),
        (
            32,
            TimestampEncodingKind::Int32,
            EdgeSortKeyTimestampKind::Int32,
        ),
    ] {
        for step in [1, 60, 3600, 86400] {
            for anchor in [-1_700_000_003i64, 0, 1_700_000_003] {
                let encoding = TimestampEncodingSpec { kind, anchor, step };
                let low = -(1i64 << (bits - 1));
                let high = (1i64 << (bits - 1)) - 1;
                for weight_bits in [0, 32] {
                    let metadata = EdgeSortKeyMetadata {
                        width_bits: bits + weight_bits,
                        timestamp: Some(EdgeSortKeyTimestampMetadata {
                            table: "events".into(),
                            column: "time".into(),
                            encoding: EdgeSortKeyTimestampEncoding {
                                kind: metadata_kind.clone(),
                                anchor,
                                step,
                            },
                        }),
                        weight: (weight_bits != 0).then(|| EdgeSortKeyWeightMetadata {
                            table: "events".into(),
                            expr: "amount".into(),
                            encoding: EdgeSortKeyWeightEncoding {
                                dtype: EdgeSortKeyWeightKind::Float32,
                            },
                        }),
                    };
                    let filter = IndexedTimeRange::matching(
                        Some(&metadata),
                        "events",
                        "time",
                    )
                    .unwrap();
                    for bucket in [
                        low - 1, low, low + 1, -2, -1, 0, 1, 2, high - 1, high, high + 1,
                    ] {
                        for remainder in [-1, 0, 1, step - 1] {
                            let time = anchor + bucket * step + remainder;
                            // Exercise the ingest encoder itself, including clipping,
                            // rather than reproducing its quantization in the test.
                            let timestamp_key = crate::encode_timestamp_value(Some(time), &encoding);
                            for weight in [0, (1u64 << weight_bits) - 1] {
                                let key = (timestamp_key << weight_bits) | weight;
                                assert!(filter.may_overlap(key, Some(time - 1), Some(time)));
                                assert!(filter.may_overlap(key, None, Some(time)));
                                assert!(filter.may_overlap(key, Some(time - 1), None));
                                if let Some(end) = unclipped_bucket_end(filter.decoder(), key) {
                                    assert!(time <= end && time > end - step);
                                    assert!(!filter.may_overlap(key, Some(end), None));
                                    assert!(!filter.may_overlap(key, None, Some(end - step)));
                                }
                            }
                        }
                    }
                    let null = crate::encode_timestamp_value(None, &encoding) << weight_bits;
                    assert!(filter.may_overlap(null, Some(100_000), Some(100_001)));
                }
            }
        }
    }
}

#[test]
fn extend_timestamp_encoding_covers_endpoint_bounds_without_clipping() {
    use crate::{
        encode_timestamp_value, extend_timestamp_encoding_for_bounds, TimestampEncodingKind,
        TimestampEncodingSpec,
    };
    use diskgraph_core::indexed_time_range::IndexedTimeRange;
    use diskgraph_core::metadata::{
        EdgeSortKeyMetadata, EdgeSortKeyTimestampEncoding, EdgeSortKeyTimestampKind,
        EdgeSortKeyTimestampMetadata,
    };

    // Case 1: Int8 with anchor=0, step=1 has ceiling 127. When edge.at <= 100
    // but dst.create_time = 200, shifting the anchor keeps Int8 unclipped.
    let mut enc = TimestampEncodingSpec {
        kind: TimestampEncodingKind::Int8,
        anchor: 0,
        step: 1,
    };
    assert!(extend_timestamp_encoding_for_bounds(&mut enc, 0, 0, 200));
    assert_eq!(enc.kind, TimestampEncodingKind::Int8);
    assert_ne!(
        encode_timestamp_value(Some(150), &enc),
        encode_timestamp_value(Some(200), &enc),
        "shifted Int8 must distinguish 150 from 200 without clipping"
    );

    // Case 2: dst.create_time = 500 exceeds Int8 span (255 buckets), so encoding
    // widens to Int16 and preserves distinction between anchor=300 and dst.create_time=500.
    let mut enc_wide = TimestampEncodingSpec {
        kind: TimestampEncodingKind::Int8,
        anchor: 0,
        step: 1,
    };
    assert!(extend_timestamp_encoding_for_bounds(
        &mut enc_wide,
        0,
        0,
        500
    ));
    assert_eq!(enc_wide.kind, TimestampEncodingKind::Int16);
    let meta = EdgeSortKeyMetadata {
        width_bits: 16,
        timestamp: Some(EdgeSortKeyTimestampMetadata {
            table: "Click".into(),
            column: "at".into(),
            encoding: EdgeSortKeyTimestampEncoding {
                kind: EdgeSortKeyTimestampKind::Int16,
                anchor: enc_wide.anchor,
                step: enc_wide.step,
            },
        }),
        weight: None,
    };
    let filter = IndexedTimeRange::matching(Some(&meta), "Click", "at").unwrap();
    let clamped_key = encode_timestamp_value(Some(500), &enc_wide);
    assert!(
        !filter.may_overlap(clamped_key, None, Some(300)),
        "clamped key for 500 must be hidden at anchor=300"
    );
    assert!(
        filter.may_overlap(clamped_key, None, Some(550)),
        "clamped key for 500 must be visible at anchor=550"
    );

    // Case 3: With 32-bit weight, total width stays <= 64 bits (widens up to Int32).
    let mut enc_weighted = TimestampEncodingSpec {
        kind: TimestampEncodingKind::Int16,
        anchor: 0,
        step: 1,
    };
    assert!(extend_timestamp_encoding_for_bounds(
        &mut enc_weighted,
        32,
        0,
        1_000_000
    ));
    assert_eq!(enc_weighted.kind, TimestampEncodingKind::Int32);
}

#[test]
fn covered_dest_clock_lookup_clamps_and_drops_null_clocks() {
    use super::{
        encode_timestamp_value, CoveredDestClockLookup, ResolvedSortKey, SortKeyComponentStore,
        SortKeyLookup, TimestampEncodingKind, TimestampEncodingSpec, RAW_TIMESTAMP_NULL,
    };
    use memmap2::MmapOptions;
    use std::io::Write;
    use tempfile::NamedTempFile;

    let make_raw_ts_store = |values: &[i64], is_edge: bool| -> SortKeyComponentStore {
        let mut f = NamedTempFile::new().unwrap();
        for &v in values {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        f.flush().unwrap();
        let mmap = unsafe { MmapOptions::new().map(f.as_file()).unwrap() };
        SortKeyComponentStore {
            width_bytes: 8,
            data: mmap,
            is_edge,
        }
    };

    let enc = TimestampEncodingSpec {
        kind: TimestampEncodingKind::Int16,
        anchor: 0,
        step: 1,
    };
    // Edge rows: 0 -> clean (edge 200 >= dest 100), 1 -> skewed (edge 100 < dest 200),
    //            2 -> null dest clock, 3 -> null edge clock.
    let edge_store = make_raw_ts_store(&[200, 100, 100, RAW_TIMESTAMP_NULL], true);
    let dest_store = make_raw_ts_store(&[100, 200, RAW_TIMESTAMP_NULL, 100], false);

    let lookup = SortKeyLookup {
        weight_bits: 0,
        timestamp: None,
        covered_clock: Some(CoveredDestClockLookup {
            edge_shards: vec![edge_store],
            dest_shards: Arc::new(vec![dest_store]),
            encoding: enc.clone(),
        }),
        weight: None,
    };

    match lookup.resolve_sort_key(0, 0, 0, 0).unwrap() {
        ResolvedSortKey::Key { key, clamped } => {
            assert!(!clamped);
            assert_eq!(key, encode_timestamp_value(Some(200), &enc));
        }
        ResolvedSortKey::DropNullClock => panic!("expected clean key"),
    }
    match lookup.resolve_sort_key(0, 1, 0, 1).unwrap() {
        ResolvedSortKey::Key { key, clamped } => {
            assert!(clamped);
            assert_eq!(key, encode_timestamp_value(Some(200), &enc));
        }
        ResolvedSortKey::DropNullClock => panic!("expected clamped key"),
    }
    assert!(matches!(
        lookup.resolve_sort_key(0, 2, 0, 2).unwrap(),
        ResolvedSortKey::DropNullClock
    ));
    assert!(matches!(
        lookup.resolve_sort_key(0, 3, 0, 3).unwrap(),
        ResolvedSortKey::DropNullClock
    ));
}
