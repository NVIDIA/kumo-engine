// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cmp::Ordering;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv6Addr};
use std::str::FromStr;
use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use arrow_array::builder::*;
use arrow_array::{ArrayRef, RecordBatch, StringArray};
use arrow_buffer::i256;
use arrow_schema::{DataType, Field, Schema, TimeUnit as ArrowTimeUnit};
use diskgraph_core::time::{Nanoseconds, TimeUnit};
use diskgraph_rowpack::{RowAccess, ValueRef};

use super::changed_at_text;
use crate::graph_config::{ColumnSpec, IngestedType, TableSpec, TimestampUnit};

pub(super) fn clock_to_timestamp_unit(clock: TimeUnit) -> TimestampUnit {
    match clock {
        TimeUnit::Nanoseconds => TimestampUnit::Nanos,
        TimeUnit::Microseconds => TimestampUnit::Micros,
        TimeUnit::Milliseconds => TimestampUnit::Millis,
        _ => TimestampUnit::Seconds,
    }
}

/// Timeless v0 defaults to 0 (1970-01-01); if any audit tick <= 0, step back to
/// `min_audit_tick - 1` strictly above DiskGraph's NaT floor.
pub(super) fn compute_timeless_v0_timestamp(
    unit: TimestampUnit,
    min_audit_tick: Option<i64>,
) -> Result<i64> {
    let Some(min_u) = min_audit_tick else {
        return Ok(0);
    };
    if min_u > 0 {
        return Ok(0);
    }
    let floor = match unit {
        TimestampUnit::Seconds => i64::from(i32::MIN) + 1,
        TimestampUnit::Millis | TimestampUnit::Micros | TimestampUnit::Nanos => i64::MIN / 2 + 1,
    };
    ensure!(
        min_u > floor,
        "audit timestamp {min_u} ({}) leaves no earlier v0 timestamp above NaT floor {floor}",
        unit.token()
    );
    Ok(min_u - 1)
}

pub(super) fn floor_ticks(nanos: i128, clock: TimeUnit) -> Option<i64> {
    i64::try_from(nanos.div_euclid(i128::from(clock.tick_nanos()))).ok()
}

fn decimal_ps(col: &ColumnSpec, decimal_meta: Option<(u8, i8)>, default_p: u32) -> (u8, i8) {
    decimal_meta.unwrap_or((
        col.precision.unwrap_or(default_p) as u8,
        col.scale.unwrap_or(0) as i8,
    ))
}

fn arrow_data_type_for_column(col: &ColumnSpec, decimal_meta: Option<(u8, i8)>) -> DataType {
    let list_of = |dt| DataType::List(Arc::new(Field::new("item", dt, true)));
    match col.ingested_dtype {
        IngestedType::Int8 => DataType::Int8,
        IngestedType::Int16 => DataType::Int16,
        IngestedType::Int32 => DataType::Int32,
        IngestedType::Int64 => DataType::Int64,
        IngestedType::UInt8 => DataType::UInt8,
        IngestedType::UInt16 => DataType::UInt16,
        IngestedType::UInt32 => DataType::UInt32,
        IngestedType::UInt64 => DataType::UInt64,
        IngestedType::Float32 => DataType::Float32,
        IngestedType::Float64 => DataType::Float64,
        IngestedType::Bool => DataType::Boolean,
        IngestedType::String | IngestedType::Uuid | IngestedType::Uuid256 | IngestedType::Ip => {
            DataType::Utf8
        }
        IngestedType::Bytes => DataType::Binary,
        IngestedType::Date => DataType::Date32,
        IngestedType::Timestamp => DataType::Timestamp(ArrowTimeUnit::Nanosecond, None),
        IngestedType::Decimal128 => {
            let (p, s) = decimal_ps(col, decimal_meta, 38);
            DataType::Decimal128(p, s)
        }
        IngestedType::Decimal256 => {
            let (p, s) = decimal_ps(col, decimal_meta, 76);
            DataType::Decimal256(p, s)
        }
        IngestedType::Float16Array | IngestedType::Float32Array => list_of(DataType::Float32),
        IngestedType::Float64Array => list_of(DataType::Float64),
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => list_of(DataType::Int64),
        IngestedType::StringArray => list_of(DataType::Utf8),
    }
}

pub(super) fn build_event_schema(
    pk_spec: &ColumnSpec,
    event_time_col: &str,
    event_time_unit: TimestampUnit,
    table: &TableSpec,
    mut_col_indices: &[usize],
    decimal_meta: &[Option<(u8, i8)>],
) -> Schema {
    let mut fields = Vec::with_capacity(2 + mut_col_indices.len());
    fields.push(Field::new(
        &pk_spec.name,
        arrow_data_type_for_column(pk_spec, None),
        false,
    ));
    fields.push(Field::new(
        event_time_col,
        DataType::Timestamp(event_time_unit.to_arrow(), None),
        false,
    ));
    for (m_pos, &col_idx) in mut_col_indices.iter().enumerate() {
        let col = &table.columns[col_idx];
        fields.push(Field::new(
            &col.name,
            arrow_data_type_for_column(col, decimal_meta[m_pos]),
            true,
        ));
    }
    Schema::new(fields)
}

#[derive(Debug, Clone)]
pub(super) enum CellValue {
    Null,
    Int64(i64),
    UInt64(u64),
    Float32(f32),
    Float64(f64),
    Bool(bool),
    Utf8(String),
    Binary(Vec<u8>),
    Date32(i32),
    TimestampNs(i64),
    Decimal128(i128),
    Decimal256([u8; 32]),
    Float32List(Vec<f32>),
    Float64List(Vec<f64>),
    Int64List(Vec<i64>),
    Utf8List(Vec<String>),
}

impl CellValue {
    pub(super) fn display_short(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Int64(v) => v.to_string(),
            Self::UInt64(v) => v.to_string(),
            Self::Float32(v) => v.to_string(),
            Self::Float64(v) => v.to_string(),
            Self::Bool(v) => v.to_string(),
            Self::Utf8(v) => v.clone(),
            Self::Binary(v) => format!("bytes({})", v.len()),
            Self::Date32(v) => format!("date({v})"),
            Self::TimestampNs(v) => changed_at_text(i128::from(*v)),
            Self::Decimal128(v) => v.to_string(),
            Self::Decimal256(v) => i256::from_le_bytes(*v).to_string(),
            Self::Float32List(v) => format!("{v:?}"),
            Self::Float64List(v) => format!("{v:?}"),
            Self::Int64List(v) => format!("{v:?}"),
            Self::Utf8List(v) => format!("{v:?}"),
        }
    }

    pub(super) fn approx_bytes(&self) -> usize {
        let heap = match self {
            Self::Utf8(v) => v.len(),
            Self::Binary(v) => v.len(),
            Self::Float32List(v) => v.len() * 4,
            Self::Float64List(v) => v.len() * 8,
            Self::Int64List(v) => v.len() * 8,
            Self::Utf8List(v) => v.iter().map(|s| s.len() + 24).sum(),
            _ => 0,
        };
        std::mem::size_of::<Self>() + heap
    }
}

pub(super) fn cell_values_equal_at_clock(a: &CellValue, b: &CellValue, clock: TimeUnit) -> bool {
    match (a, b) {
        (CellValue::TimestampNs(x), CellValue::TimestampNs(y)) => {
            floor_ticks(i128::from(*x), clock) == floor_ticks(i128::from(*y), clock)
        }
        _ => cell_values_equal(a, b),
    }
}

pub(super) fn value_ref_to_cell_value(v: ValueRef<'_>, clock: TimeUnit) -> CellValue {
    match v {
        ValueRef::Null => CellValue::Null,
        ValueRef::Int64(x) => CellValue::Int64(x),
        ValueRef::Int32(x) => CellValue::Int64(i64::from(x)),
        ValueRef::UInt64(x) => CellValue::UInt64(x),
        ValueRef::UInt32(x) => CellValue::UInt64(u64::from(x)),
        ValueRef::Float64(x) => CellValue::Float64(x),
        ValueRef::Float32(x) => CellValue::Float32(x),
        ValueRef::Bool(x) => CellValue::Bool(x),
        ValueRef::String(s) => CellValue::Utf8(s.to_string()),
        ValueRef::Bytes(b) => CellValue::Binary(b.to_vec()),
        ValueRef::Uuid(b) => CellValue::Utf8(format_uuid(&b)),
        ValueRef::Uuid256(b) => CellValue::Utf8(format_uuid256(&b)),
        ValueRef::Ip(b) => CellValue::Utf8(format_ip(&b)),
        ValueRef::Date(d) => CellValue::Date32(d),
        ValueRef::Timestamp(ticks) => {
            CellValue::TimestampNs(ticks.saturating_mul(clock.tick_nanos()))
        }
        ValueRef::Decimal128(d) => CellValue::Decimal128(d),
        ValueRef::Decimal256(d) => CellValue::Decimal256(d),
        ValueRef::Float32Array(xs) => CellValue::Float32List(xs.to_vec()),
        ValueRef::Float64Array(xs) => CellValue::Float64List(xs.to_vec()),
        ValueRef::Int8Array(xs) => CellValue::Int64List(xs.iter().map(|&x| i64::from(x)).collect()),
        ValueRef::Int16Array(xs) => {
            CellValue::Int64List(xs.iter().map(|&x| i64::from(x)).collect())
        }
        ValueRef::Int32Array(xs) => {
            CellValue::Int64List(xs.iter().map(|&x| i64::from(x)).collect())
        }
        ValueRef::Int64Array(xs) => CellValue::Int64List(xs.to_vec()),
        ValueRef::StringArray(xs) => {
            CellValue::Utf8List(xs.iter().map(|s| (*s).to_string()).collect())
        }
    }
}

pub(super) fn cell_value_to_array1(
    val: &CellValue,
    col: &ColumnSpec,
    decimal_meta: Option<(u8, i8)>,
) -> Result<ArrayRef> {
    let mut b = ColumnBuilder::new(col, decimal_meta)?;
    b.append(val)?;
    Ok(b.finish())
}

pub(super) fn cell_values_equal(a: &CellValue, b: &CellValue) -> bool {
    match (a, b) {
        (CellValue::Null, CellValue::Null) => true,
        (CellValue::Int64(x), CellValue::Int64(y))
        | (CellValue::TimestampNs(x), CellValue::TimestampNs(y)) => x == y,
        (CellValue::UInt64(x), CellValue::UInt64(y)) => x == y,
        (CellValue::Float32(x), CellValue::Float32(y)) => x == y || (x.is_nan() && y.is_nan()),
        (CellValue::Float64(x), CellValue::Float64(y)) => x == y || (x.is_nan() && y.is_nan()),
        (CellValue::Bool(x), CellValue::Bool(y)) => x == y,
        (CellValue::Utf8(x), CellValue::Utf8(y)) => x == y,
        (CellValue::Binary(x), CellValue::Binary(y)) => x == y,
        (CellValue::Date32(x), CellValue::Date32(y)) => x == y,
        (CellValue::Decimal128(x), CellValue::Decimal128(y)) => x == y,
        (CellValue::Decimal256(x), CellValue::Decimal256(y)) => x == y,
        (CellValue::Float32List(x), CellValue::Float32List(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        }
        (CellValue::Float64List(x), CellValue::Float64List(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        }
        (CellValue::Int64List(x), CellValue::Int64List(y)) => x == y,
        (CellValue::Utf8List(x), CellValue::Utf8List(y)) => x == y,
        _ => false,
    }
}

pub(super) fn read_cell_value(
    access: &mut RowAccess<'_>,
    idx: usize,
    col: &ColumnSpec,
) -> Result<CellValue> {
    if access.array(idx)?.is_null(access.row()) {
        return Ok(CellValue::Null);
    }
    Ok(match col.ingested_dtype {
        IngestedType::Int8 => match access.get_int32(idx)? {
            Some(v) => CellValue::Int64(i64::from(i8::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::Int16 => match access.get_int32(idx)? {
            Some(v) => CellValue::Int64(i64::from(i16::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::Int32 => access
            .get_int32(idx)?
            .map_or(CellValue::Null, |v| CellValue::Int64(i64::from(v))),
        IngestedType::Int64 => access
            .get_int64(idx)?
            .map_or(CellValue::Null, CellValue::Int64),
        IngestedType::UInt8 => match access.get_uint32(idx)? {
            Some(v) => CellValue::UInt64(u64::from(u8::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::UInt16 => match access.get_uint32(idx)? {
            Some(v) => CellValue::UInt64(u64::from(u16::try_from(v)?)),
            None => CellValue::Null,
        },
        IngestedType::UInt32 => access
            .get_uint32(idx)?
            .map_or(CellValue::Null, |v| CellValue::UInt64(u64::from(v))),
        IngestedType::UInt64 => access
            .get_uint64(idx)?
            .map_or(CellValue::Null, CellValue::UInt64),
        IngestedType::Float32 => access
            .get_float32(idx)?
            .map_or(CellValue::Null, CellValue::Float32),
        IngestedType::Float64 => access
            .get_float64(idx)?
            .map_or(CellValue::Null, CellValue::Float64),
        IngestedType::Bool => access
            .get_bool(idx)?
            .map_or(CellValue::Null, CellValue::Bool),
        IngestedType::String => access
            .with_string(idx, |s| Ok(s.to_string()))?
            .map_or(CellValue::Null, CellValue::Utf8),
        IngestedType::Uuid => access
            .get_uuid(idx)?
            .map_or(CellValue::Null, |b| CellValue::Utf8(format_uuid(&b))),
        IngestedType::Uuid256 => access
            .get_uuid256(idx)?
            .map_or(CellValue::Null, |b| CellValue::Utf8(format_uuid256(&b))),
        IngestedType::Ip => access
            .get_ip(idx)?
            .map_or(CellValue::Null, |b| CellValue::Utf8(format_ip(&b))),
        IngestedType::Bytes => access
            .with_bytes(idx, |b| Ok(b.to_vec()))?
            .map_or(CellValue::Null, CellValue::Binary),
        IngestedType::Date => access
            .get_date(idx)?
            .map_or(CellValue::Null, CellValue::Date32),
        IngestedType::Timestamp => access
            .timestamp_in::<Nanoseconds>(idx)?
            .map_or(CellValue::Null, CellValue::TimestampNs),
        IngestedType::Decimal128 => access
            .get_decimal128(idx)?
            .map_or(CellValue::Null, CellValue::Decimal128),
        IngestedType::Decimal256 => access
            .get_decimal256(idx)?
            .map_or(CellValue::Null, CellValue::Decimal256),
        IngestedType::Float16Array => access
            .with_float32_array(idx, |v| {
                Ok(v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect())
            })?
            .map_or(CellValue::Null, CellValue::Float32List),
        IngestedType::Float32Array => access
            .with_float32_array(idx, |v| Ok(v.to_vec()))?
            .map_or(CellValue::Null, CellValue::Float32List),
        IngestedType::Float64Array => access
            .with_float64_array(idx, |v| Ok(v.to_vec()))?
            .map_or(CellValue::Null, CellValue::Float64List),
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => access
            .with_int64_array(idx, |v| Ok(v.to_vec()))?
            .map_or(CellValue::Null, CellValue::Int64List),
        IngestedType::StringArray => access
            .with_string_array(idx, |v| Ok(v.iter().map(|s| (*s).to_string()).collect()))?
            .map_or(CellValue::Null, CellValue::Utf8List),
    })
}

fn format_uuid(b: &[u8; 16]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

fn format_uuid256(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn format_ip(bytes: &[u8; 16]) -> String {
    let v6 = Ipv6Addr::from(*bytes);
    v6.to_ipv4_mapped().map_or_else(
        || IpAddr::V6(v6).to_string(),
        |v4| IpAddr::V4(v4).to_string(),
    )
}

pub(super) fn format_pk_bytes(pk_bytes: &[u8], pk_spec: &ColumnSpec) -> Option<String> {
    let mut slice = pk_bytes;
    let key = crate::read_key_from_buf_for_type(&mut slice, &pk_spec.ingested_dtype).ok()?;
    Some(match key {
        crate::mapping::Key::Int(v) => match pk_spec.ingested_dtype {
            IngestedType::UInt8
            | IngestedType::UInt16
            | IngestedType::UInt32
            | IngestedType::UInt64 => v.to_string(),
            _ => (v as i64).to_string(),
        },
        crate::mapping::Key::Bytes(b) => {
            String::from_utf8(b).unwrap_or_else(|e| format!("bytes({})", e.into_bytes().len()))
        }
        crate::mapping::Key::Uuid(b) => format_uuid(&b),
        crate::mapping::Key::Uuid256(b) => format_uuid256(&b),
        crate::mapping::Key::Ip(b) => format_ip(&b),
    })
}

pub(super) fn parse_audit_string(
    raw: Option<&str>,
    col: &ColumnSpec,
    decimal_meta: Option<(u8, i8)>,
    access: &mut RowAccess<'_>,
) -> std::result::Result<CellValue, String> {
    let Some(s) = raw else {
        return Ok(CellValue::Null);
    };
    let bad = || format!("{} does not parse as {:?}", col.name, col.ingested_dtype);
    let t = s.trim();

    match col.ingested_dtype {
        IngestedType::String => Ok(CellValue::Utf8(s.to_string())),
        IngestedType::Int8 => t
            .parse::<i8>()
            .map(|v| CellValue::Int64(i64::from(v)))
            .map_err(|_| bad()),
        IngestedType::Int16 => t
            .parse::<i16>()
            .map(|v| CellValue::Int64(i64::from(v)))
            .map_err(|_| bad()),
        IngestedType::Int32 => t
            .parse::<i32>()
            .map(|v| CellValue::Int64(i64::from(v)))
            .map_err(|_| bad()),
        IngestedType::Int64 => t.parse::<i64>().map(CellValue::Int64).map_err(|_| bad()),
        IngestedType::UInt8 => t
            .parse::<u8>()
            .map(|v| CellValue::UInt64(u64::from(v)))
            .map_err(|_| bad()),
        IngestedType::UInt16 => t
            .parse::<u16>()
            .map(|v| CellValue::UInt64(u64::from(v)))
            .map_err(|_| bad()),
        IngestedType::UInt32 => t
            .parse::<u32>()
            .map(|v| CellValue::UInt64(u64::from(v)))
            .map_err(|_| bad()),
        IngestedType::UInt64 => t.parse::<u64>().map(CellValue::UInt64).map_err(|_| bad()),
        IngestedType::Float32 => t.parse::<f32>().map(CellValue::Float32).map_err(|_| bad()),
        IngestedType::Float64 => t.parse::<f64>().map(CellValue::Float64).map_err(|_| bad()),
        IngestedType::Bool => match t.to_ascii_lowercase().as_str() {
            "true" | "t" | "1" | "yes" | "y" => Ok(CellValue::Bool(true)),
            "false" | "f" | "0" | "no" | "n" => Ok(CellValue::Bool(false)),
            _ => Err(bad()),
        },
        IngestedType::Float64Array => parse_num_list::<f64>(s)
            .map(CellValue::Float64List)
            .ok_or_else(bad),
        IngestedType::Float16Array => parse_num_list::<f32>(s)
            .map(|vs| {
                CellValue::Float32List(
                    vs.into_iter()
                        .map(|v| half::f16::from_f32(v).to_f32())
                        .collect(),
                )
            })
            .ok_or_else(bad),
        IngestedType::Float32Array => parse_num_list::<f32>(s)
            .map(CellValue::Float32List)
            .ok_or_else(bad),
        IngestedType::Int8Array
        | IngestedType::Int16Array
        | IngestedType::Int32Array
        | IngestedType::Int64Array => parse_i64_list(s, &col.ingested_dtype)
            .map(CellValue::Int64List)
            .ok_or_else(bad),
        IngestedType::StringArray => {
            let delim = col.multicategorical_delimiter.as_deref().unwrap_or(",");
            parse_string_list(s, delim)
                .map(CellValue::Utf8List)
                .ok_or_else(bad)
        }
        IngestedType::Bytes => Ok(CellValue::Binary(s.as_bytes().to_vec())),
        // Delegate complex string formats to RowAccess so parsing matches DiskGraph ingest.
        IngestedType::Date
        | IngestedType::Timestamp
        | IngestedType::Decimal128
        | IngestedType::Decimal256
        | IngestedType::Uuid
        | IngestedType::Uuid256
        | IngestedType::Ip => {
            let col_arr: [ArrayRef; 1] = [Arc::new(StringArray::from_iter_values([s]))];
            access.set_cols(&col_arr);
            access.set_row(0);
            match col.ingested_dtype {
                IngestedType::Date => access
                    .get_date(0)
                    .ok()
                    .flatten()
                    .or_else(|| {
                        access
                            .timestamp_in::<Nanoseconds>(0)
                            .ok()
                            .flatten()
                            .and_then(|ns| {
                                i32::try_from(i128::from(ns).div_euclid(86_400_000_000_000)).ok()
                            })
                    })
                    .map(CellValue::Date32)
                    .ok_or_else(bad),
                IngestedType::Timestamp => access
                    .timestamp_in::<Nanoseconds>(0)
                    .ok()
                    .flatten()
                    .map(CellValue::TimestampNs)
                    .ok_or_else(bad),
                IngestedType::Decimal128 => {
                    let v = access.get_decimal128(0).ok().flatten().ok_or_else(bad)?;
                    if decimal_meta
                        .is_some_and(|(p, _)| !decimal_fits_precision(i256::from_i128(v), p))
                    {
                        return Err(bad());
                    }
                    Ok(CellValue::Decimal128(v))
                }
                IngestedType::Decimal256 => {
                    let v = access.get_decimal256(0).ok().flatten().ok_or_else(bad)?;
                    if decimal_meta
                        .is_some_and(|(p, _)| !decimal_fits_precision(i256::from_le_bytes(v), p))
                    {
                        return Err(bad());
                    }
                    Ok(CellValue::Decimal256(v))
                }
                IngestedType::Uuid => access
                    .get_uuid(0)
                    .ok()
                    .flatten()
                    .map(|b| CellValue::Utf8(format_uuid(&b)))
                    .ok_or_else(bad),
                IngestedType::Uuid256 => access
                    .get_uuid256(0)
                    .ok()
                    .flatten()
                    .map(|b| CellValue::Utf8(format_uuid256(&b)))
                    .ok_or_else(bad),
                IngestedType::Ip => access
                    .get_ip(0)
                    .ok()
                    .flatten()
                    .map(|b| CellValue::Utf8(format_ip(&b)))
                    .ok_or_else(bad),
                _ => unreachable!(),
            }
        }
    }
}

fn decimal_fits_precision(value: i256, precision: u8) -> bool {
    value
        .checked_abs()
        .map(|v| v.checked_ilog10().map_or(0, |log| log + 1))
        .is_some_and(|digits| digits <= u32::from(precision))
}

fn strip_brackets(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix('[')
        .and_then(|v| v.strip_suffix(']'))
        .unwrap_or(t)
        .trim()
}

fn parse_num_list<T: FromStr>(s: &str) -> Option<Vec<T>> {
    let inner = strip_brackets(s);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|v| v.trim().parse::<T>().ok())
        .collect()
}

fn parse_i64_list(s: &str, dtype: &IngestedType) -> Option<Vec<i64>> {
    let inner = strip_brackets(s);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    inner
        .split(',')
        .map(|v| {
            let n = v.trim().parse::<i64>().ok()?;
            match dtype {
                IngestedType::Int8Array => i8::try_from(n).ok().map(i64::from),
                IngestedType::Int16Array => i16::try_from(n).ok().map(i64::from),
                IngestedType::Int32Array => i32::try_from(n).ok().map(i64::from),
                _ => Some(n),
            }
        })
        .collect()
}

fn parse_string_list(s: &str, delim: &str) -> Option<Vec<String>> {
    let trimmed = s.trim();
    if trimmed.starts_with('[') && trimmed.ends_with(']') {
        if let Ok(parsed) = serde_json::from_str::<Vec<String>>(trimmed) {
            return Some(parsed);
        }
    }
    let inner = strip_brackets(trimmed);
    if inner.is_empty() {
        return Some(Vec::new());
    }
    if delim.is_empty() {
        return Some(vec![inner.to_string()]);
    }
    Some(
        inner
            .split(delim)
            .filter_map(|item| {
                let t = item.trim();
                if t.is_empty() {
                    return None;
                }
                let unquoted = t
                    .strip_prefix('"')
                    .and_then(|v| v.strip_suffix('"'))
                    .or_else(|| t.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')))
                    .unwrap_or(t);
                Some(unquoted.to_string())
            })
            .collect(),
    )
}

enum ColumnBuilder {
    Int8(Int8Builder),
    Int16(Int16Builder),
    Int32(Int32Builder),
    Int64(Int64Builder),
    UInt8(UInt8Builder),
    UInt16(UInt16Builder),
    UInt32(UInt32Builder),
    UInt64(UInt64Builder),
    Float32(Float32Builder),
    Float64(Float64Builder),
    Bool(BooleanBuilder),
    Utf8(StringBuilder),
    Binary(BinaryBuilder),
    Date32(Date32Builder),
    TimestampNs(TimestampNanosecondBuilder),
    Decimal128(Decimal128Builder),
    Decimal256(Decimal256Builder),
    Float32List(ListBuilder<Float32Builder>),
    Float64List(ListBuilder<Float64Builder>),
    Int64List(ListBuilder<Int64Builder>),
    Utf8List(ListBuilder<StringBuilder>),
}

macro_rules! dispatch_builder {
    ($self:expr, $b:ident => $body:expr) => {
        match $self {
            Self::Int8($b) => $body,
            Self::Int16($b) => $body,
            Self::Int32($b) => $body,
            Self::Int64($b) => $body,
            Self::UInt8($b) => $body,
            Self::UInt16($b) => $body,
            Self::UInt32($b) => $body,
            Self::UInt64($b) => $body,
            Self::Float32($b) => $body,
            Self::Float64($b) => $body,
            Self::Bool($b) => $body,
            Self::Utf8($b) => $body,
            Self::Binary($b) => $body,
            Self::Date32($b) => $body,
            Self::TimestampNs($b) => $body,
            Self::Decimal128($b) => $body,
            Self::Decimal256($b) => $body,
            Self::Float32List($b) => $body,
            Self::Float64List($b) => $body,
            Self::Int64List($b) => $body,
            Self::Utf8List($b) => $body,
        }
    };
}

impl ColumnBuilder {
    fn new(col: &ColumnSpec, decimal_meta: Option<(u8, i8)>) -> Result<Self> {
        Ok(match col.ingested_dtype {
            IngestedType::Int8 => Self::Int8(Int8Builder::new()),
            IngestedType::Int16 => Self::Int16(Int16Builder::new()),
            IngestedType::Int32 => Self::Int32(Int32Builder::new()),
            IngestedType::Int64 => Self::Int64(Int64Builder::new()),
            IngestedType::UInt8 => Self::UInt8(UInt8Builder::new()),
            IngestedType::UInt16 => Self::UInt16(UInt16Builder::new()),
            IngestedType::UInt32 => Self::UInt32(UInt32Builder::new()),
            IngestedType::UInt64 => Self::UInt64(UInt64Builder::new()),
            IngestedType::Float32 => Self::Float32(Float32Builder::new()),
            IngestedType::Float64 => Self::Float64(Float64Builder::new()),
            IngestedType::Bool => Self::Bool(BooleanBuilder::new()),
            IngestedType::String
            | IngestedType::Uuid
            | IngestedType::Uuid256
            | IngestedType::Ip => Self::Utf8(StringBuilder::new()),
            IngestedType::Bytes => Self::Binary(BinaryBuilder::new()),
            IngestedType::Date => Self::Date32(Date32Builder::new()),
            IngestedType::Timestamp => Self::TimestampNs(TimestampNanosecondBuilder::new()),
            IngestedType::Decimal128 => {
                let (p, s) = decimal_ps(col, decimal_meta, 38);
                Self::Decimal128(Decimal128Builder::new().with_precision_and_scale(p, s)?)
            }
            IngestedType::Decimal256 => {
                let (p, s) = decimal_ps(col, decimal_meta, 76);
                Self::Decimal256(Decimal256Builder::new().with_precision_and_scale(p, s)?)
            }
            IngestedType::Float16Array | IngestedType::Float32Array => {
                Self::Float32List(ListBuilder::new(Float32Builder::new()))
            }
            IngestedType::Float64Array => {
                Self::Float64List(ListBuilder::new(Float64Builder::new()))
            }
            IngestedType::Int8Array
            | IngestedType::Int16Array
            | IngestedType::Int32Array
            | IngestedType::Int64Array => Self::Int64List(ListBuilder::new(Int64Builder::new())),
            IngestedType::StringArray => Self::Utf8List(ListBuilder::new(StringBuilder::new())),
        })
    }

    fn append(&mut self, value: &CellValue) -> Result<()> {
        if matches!(value, CellValue::Null) {
            dispatch_builder!(self, b => b.append_null());
            return Ok(());
        }
        match (self, value) {
            (Self::Int8(b), CellValue::Int64(v)) => b.append_value(i8::try_from(*v)?),
            (Self::Int16(b), CellValue::Int64(v)) => b.append_value(i16::try_from(*v)?),
            (Self::Int32(b), CellValue::Int64(v)) => b.append_value(i32::try_from(*v)?),
            (Self::Int64(b), CellValue::Int64(v)) => b.append_value(*v),
            (Self::UInt8(b), CellValue::UInt64(v)) => b.append_value(u8::try_from(*v)?),
            (Self::UInt16(b), CellValue::UInt64(v)) => b.append_value(u16::try_from(*v)?),
            (Self::UInt32(b), CellValue::UInt64(v)) => b.append_value(u32::try_from(*v)?),
            (Self::UInt64(b), CellValue::UInt64(v)) => b.append_value(*v),
            (Self::Float32(b), CellValue::Float32(v)) => b.append_value(*v),
            (Self::Float64(b), CellValue::Float64(v)) => b.append_value(*v),
            (Self::Bool(b), CellValue::Bool(v)) => b.append_value(*v),
            (Self::Utf8(b), CellValue::Utf8(v)) => b.append_value(v),
            (Self::Binary(b), CellValue::Binary(v)) => b.append_value(v),
            (Self::Date32(b), CellValue::Date32(v)) => b.append_value(*v),
            (Self::TimestampNs(b), CellValue::TimestampNs(v)) => b.append_value(*v),
            (Self::Decimal128(b), CellValue::Decimal128(v)) => b.append_value(*v),
            (Self::Decimal256(b), CellValue::Decimal256(v)) => {
                b.append_value(i256::from_le_bytes(*v))
            }
            (Self::Float32List(b), CellValue::Float32List(vals)) => {
                b.values().append_slice(vals);
                b.append(true);
            }
            (Self::Float64List(b), CellValue::Float64List(vals)) => {
                b.values().append_slice(vals);
                b.append(true);
            }
            (Self::Int64List(b), CellValue::Int64List(vals)) => {
                b.values().append_slice(vals);
                b.append(true);
            }
            (Self::Utf8List(b), CellValue::Utf8List(vals)) => {
                for v in vals {
                    b.values().append_value(v);
                }
                b.append(true);
            }
            (_, other) => bail!("type mismatch appending {other:?} to event column builder"),
        }
        Ok(())
    }

    fn finish(&mut self) -> ArrayRef {
        dispatch_builder!(self, b => Arc::new(b.finish()))
    }
}

enum EventTimeBuilder {
    Second(TimestampSecondBuilder),
    Millisecond(TimestampMillisecondBuilder),
    Microsecond(TimestampMicrosecondBuilder),
    Nanosecond(TimestampNanosecondBuilder),
}

impl EventTimeBuilder {
    fn new(unit: TimestampUnit) -> Self {
        match unit {
            TimestampUnit::Seconds => Self::Second(TimestampSecondBuilder::new()),
            TimestampUnit::Millis => Self::Millisecond(TimestampMillisecondBuilder::new()),
            TimestampUnit::Micros => Self::Microsecond(TimestampMicrosecondBuilder::new()),
            TimestampUnit::Nanos => Self::Nanosecond(TimestampNanosecondBuilder::new()),
        }
    }
    fn append_value(&mut self, ts: i64) {
        match self {
            Self::Second(b) => b.append_value(ts),
            Self::Millisecond(b) => b.append_value(ts),
            Self::Microsecond(b) => b.append_value(ts),
            Self::Nanosecond(b) => b.append_value(ts),
        }
    }
    fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Second(b) => Arc::new(b.finish()),
            Self::Millisecond(b) => Arc::new(b.finish()),
            Self::Microsecond(b) => Arc::new(b.finish()),
            Self::Nanosecond(b) => Arc::new(b.finish()),
        }
    }
}

pub(super) struct EventBatchBuilder {
    schema: Arc<Schema>,
    pk: ColumnBuilder,
    time: EventTimeBuilder,
    mut_cols: Vec<ColumnBuilder>,
    rows: usize,
}

impl EventBatchBuilder {
    pub(super) fn new(
        pk_spec: &ColumnSpec,
        event_time_unit: TimestampUnit,
        mut_specs: &[ColumnSpec],
        decimal_meta: &[Option<(u8, i8)>],
        schema: Arc<Schema>,
    ) -> Result<Self> {
        let mut_cols = mut_specs
            .iter()
            .enumerate()
            .map(|(i, spec)| ColumnBuilder::new(spec, decimal_meta[i]))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            schema,
            pk: ColumnBuilder::new(pk_spec, None)?,
            time: EventTimeBuilder::new(event_time_unit),
            mut_cols,
            rows: 0,
        })
    }

    pub(super) fn len(&self) -> usize {
        self.rows
    }

    pub(super) fn push_row(
        &mut self,
        pk_val: &CellValue,
        ts: i64,
        values: &[CellValue],
    ) -> Result<()> {
        self.pk.append(pk_val)?;
        self.time.append_value(ts);
        for (builder, val) in self.mut_cols.iter_mut().zip(values.iter()) {
            builder.append(val)?;
        }
        self.rows += 1;
        Ok(())
    }

    pub(super) fn finish_batch(&mut self) -> Result<RecordBatch> {
        let mut arrays = Vec::with_capacity(2 + self.mut_cols.len());
        arrays.push(self.pk.finish());
        arrays.push(self.time.finish());
        for col in &mut self.mut_cols {
            arrays.push(col.finish());
        }
        self.rows = 0;
        Ok(RecordBatch::try_new(self.schema.clone(), arrays)?)
    }
}

pub(super) struct BaseRec {
    pub pk_bytes: Vec<u8>,
    pub pk_val: CellValue,
    pub create_time_ns: Option<i128>,
    pub values: Vec<CellValue>,
}

impl BaseRec {
    pub(super) fn approx_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.pk_bytes.len()
            + self.pk_val.approx_bytes()
            + self
                .values
                .iter()
                .map(CellValue::approx_bytes)
                .sum::<usize>()
    }

    pub(super) fn cmp_key(&self, other: &Self) -> Ordering {
        self.pk_bytes.cmp(&other.pk_bytes)
    }

    pub(super) fn write_parts_bin<W: Write>(
        w: &mut W,
        pk_bytes: &[u8],
        pk_val: &CellValue,
        create_time_ns: Option<i128>,
        values: &[CellValue],
    ) -> io::Result<()> {
        match create_time_ns {
            None => w.write_all(&[0])?,
            Some(ns) => match i64::try_from(ns) {
                Ok(ns64) => write_tagged(w, 1, &ns64.to_le_bytes())?,
                Err(_) => write_tagged(w, 2, &ns.to_le_bytes())?,
            },
        }
        write_bytes(w, pk_bytes)?;
        write_cell_value(w, pk_val)?;
        let len = u32::try_from(values.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many columns"))?;
        write_varu32(w, len)?;
        for v in values {
            write_cell_value(w, v)?;
        }
        Ok(())
    }

    pub(super) fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        Self::write_parts_bin(
            w,
            &self.pk_bytes,
            &self.pk_val,
            self.create_time_ns,
            &self.values,
        )
    }

    pub(super) fn read_bin<R: Read>(r: &mut R) -> io::Result<Option<Self>> {
        let Some(tag) = read_opt_u8(r)? else {
            return Ok(None);
        };
        let create_time_ns = match tag {
            0 => None,
            1 => Some(i128::from(i64::from_le_bytes(read_arr(r)?))),
            2 => Some(i128::from_le_bytes(read_arr(r)?)),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid base create_time tag {other}"),
                ));
            }
        };
        let pk_bytes = read_bytes(r)?;
        let pk_val = read_cell_value_bin(r)?;
        let len = read_varu32(r)? as usize;
        let values = (0..len)
            .map(|_| read_cell_value_bin(r))
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Some(Self {
            pk_bytes,
            pk_val,
            create_time_ns,
            values,
        }))
    }
}

pub(super) struct AuditRec {
    pub pk_bytes: Box<[u8]>,
    pub col_idx: u32,
    pub raw_ts_ns: i128,
    pub tick: i64,
    pub row_order: u64,
    pub old_value: Option<Box<str>>,
    pub new_value: Option<Box<str>>,
}

impl AuditRec {
    pub(super) fn approx_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.pk_bytes.len()
            + self.old_value.as_deref().map_or(0, str::len)
            + self.new_value.as_deref().map_or(0, str::len)
    }

    pub(super) fn cmp_key(&self, other: &Self) -> Ordering {
        (&*self.pk_bytes, self.tick, self.raw_ts_ns, self.row_order).cmp(&(
            &*other.pk_bytes,
            other.tick,
            other.raw_ts_ns,
            other.row_order,
        ))
    }

    pub(super) fn write_parts_bin<W: Write>(
        w: &mut W,
        pk_bytes: &[u8],
        col_idx: u32,
        raw_ts_ns: i128,
        row_order: u64,
        old_value: Option<&str>,
        new_value: Option<&str>,
    ) -> io::Result<()> {
        if let Ok(ts64) = i64::try_from(raw_ts_ns) {
            write_tagged(w, 1, &ts64.to_le_bytes())?;
        } else {
            write_tagged(w, 2, &raw_ts_ns.to_le_bytes())?;
        }
        write_bytes(w, pk_bytes)?;
        write_varu32(w, col_idx)?;
        write_varu64(w, row_order)?;
        write_opt_str(w, old_value)?;
        write_opt_str(w, new_value)
    }

    pub(super) fn write_bin<W: Write>(&self, w: &mut W) -> io::Result<()> {
        Self::write_parts_bin(
            w,
            &self.pk_bytes,
            self.col_idx,
            self.raw_ts_ns,
            self.row_order,
            self.old_value.as_deref(),
            self.new_value.as_deref(),
        )
    }

    pub(super) fn read_bin<R: Read>(r: &mut R, clock: TimeUnit) -> io::Result<Option<Self>> {
        let Some(tag) = read_opt_u8(r)? else {
            return Ok(None);
        };
        let raw_ts_ns = match tag {
            1 => i128::from(i64::from_le_bytes(read_arr(r)?)),
            2 => i128::from_le_bytes(read_arr(r)?),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid audit timestamp tag {other}"),
                ));
            }
        };
        let pk_bytes = read_bytes(r)?.into_boxed_slice();
        let col_idx = read_varu32(r)?;
        let row_order = read_varu64(r)?;
        let old_value = read_opt_str(r)?;
        let new_value = read_opt_str(r)?;
        let tick = super::audit::ceil_ticks(raw_ts_ns, clock).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "audit timestamp outside index clock",
            )
        })?;
        Ok(Some(Self {
            pk_bytes,
            col_idx,
            raw_ts_ns,
            tick,
            row_order,
            old_value,
            new_value,
        }))
    }
}

pub(super) fn read_opt_u8<R: Read>(r: &mut R) -> io::Result<Option<u8>> {
    let mut b = [0u8; 1];
    match r.read_exact(&mut b) {
        Ok(()) => Ok(Some(b[0])),
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(None),
        Err(e) => Err(e),
    }
}

pub(super) fn read_arr<const N: usize, R: Read>(r: &mut R) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

pub(super) fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    Ok(read_arr::<1, _>(r)?[0])
}

pub(super) fn write_varu32<W: Write>(w: &mut W, mut v: u32) -> io::Result<()> {
    let mut buf = [0u8; 5];
    let mut i = 0;
    while v >= 0x80 {
        buf[i] = (v as u8) | 0x80;
        v >>= 7;
        i += 1;
    }
    buf[i] = v as u8;
    w.write_all(&buf[..=i])
}

pub(super) fn read_varu32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut out = 0u32;
    let mut shift = 0u32;
    loop {
        let b = read_u8(r)?;
        if shift == 28 && (b & 0xf0) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varu32 overflow",
            ));
        }
        out |= u32::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
}

pub(super) fn write_varu64<W: Write>(w: &mut W, mut v: u64) -> io::Result<()> {
    let mut buf = [0u8; 10];
    let mut i = 0;
    while v >= 0x80 {
        buf[i] = (v as u8) | 0x80;
        v >>= 7;
        i += 1;
    }
    buf[i] = v as u8;
    w.write_all(&buf[..=i])
}

pub(super) fn read_varu64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut out = 0u64;
    let mut shift = 0u32;
    loop {
        let b = read_u8(r)?;
        if shift == 63 && b > 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "varu64 overflow",
            ));
        }
        out |= u64::from(b & 0x7f) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
}

pub(super) fn write_tagged<W: Write>(w: &mut W, tag: u8, bytes: &[u8]) -> io::Result<()> {
    w.write_all(&[tag])?;
    w.write_all(bytes)
}

pub(super) fn write_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    let len = u32::try_from(bytes.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "byte slice exceeds u32::MAX"))?;
    write_varu32(w, len)?;
    w.write_all(bytes)
}

fn write_list<W: Write, T>(
    w: &mut W,
    tag: u8,
    xs: &[T],
    mut f: impl FnMut(&mut W, &T) -> io::Result<()>,
) -> io::Result<()> {
    let len = u32::try_from(xs.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "list exceeds u32::MAX"))?;
    w.write_all(&[tag])?;
    write_varu32(w, len)?;
    for x in xs {
        f(w, x)?;
    }
    Ok(())
}

pub(super) fn read_bytes<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let len = read_varu32(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(buf)
}

fn read_utf8<R: Read>(r: &mut R) -> io::Result<String> {
    String::from_utf8(read_bytes(r)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn write_opt_str<W: Write>(w: &mut W, s: Option<&str>) -> io::Result<()> {
    match s {
        None => write_varu32(w, 0),
        Some(v) => {
            let len_plus_one = u32::try_from(v.len())
                .ok()
                .and_then(|n| n.checked_add(1))
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "string exceeds u32::MAX - 1")
                })?;
            write_varu32(w, len_plus_one)?;
            w.write_all(v.as_bytes())
        }
    }
}

fn read_opt_str<R: Read>(r: &mut R) -> io::Result<Option<Box<str>>> {
    let len_plus_one = read_varu32(r)? as usize;
    if len_plus_one == 0 {
        return Ok(None);
    }
    let mut buf = vec![0u8; len_plus_one - 1];
    r.read_exact(&mut buf)?;
    let s = String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    Ok(Some(s.into_boxed_str()))
}

pub(super) fn write_cell_value<W: Write>(w: &mut W, val: &CellValue) -> io::Result<()> {
    match val {
        CellValue::Null => w.write_all(&[0]),
        CellValue::Int64(v) => write_tagged(w, 1, &v.to_le_bytes()),
        CellValue::UInt64(v) => write_tagged(w, 2, &v.to_le_bytes()),
        CellValue::Float32(v) => write_tagged(w, 3, &v.to_le_bytes()),
        CellValue::Float64(v) => write_tagged(w, 4, &v.to_le_bytes()),
        CellValue::Bool(v) => w.write_all(&[5, u8::from(*v)]),
        CellValue::Utf8(v) => {
            w.write_all(&[6])?;
            write_bytes(w, v.as_bytes())
        }
        CellValue::Binary(v) => {
            w.write_all(&[7])?;
            write_bytes(w, v)
        }
        CellValue::Date32(v) => write_tagged(w, 8, &v.to_le_bytes()),
        CellValue::TimestampNs(v) => write_tagged(w, 9, &v.to_le_bytes()),
        CellValue::Decimal128(v) => write_tagged(w, 10, &v.to_le_bytes()),
        CellValue::Decimal256(v) => write_tagged(w, 11, v),
        CellValue::Float32List(vs) => write_list(w, 12, vs, |w, v| w.write_all(&v.to_le_bytes())),
        CellValue::Float64List(vs) => write_list(w, 13, vs, |w, v| w.write_all(&v.to_le_bytes())),
        CellValue::Int64List(vs) => write_list(w, 14, vs, |w, v| w.write_all(&v.to_le_bytes())),
        CellValue::Utf8List(vs) => write_list(w, 15, vs, |w, v| write_bytes(w, v.as_bytes())),
    }
}

pub(super) fn read_cell_value_bin<R: Read>(r: &mut R) -> io::Result<CellValue> {
    macro_rules! read_list {
        ($variant:ident, $fn:expr) => {{
            let len = read_varu32(r)? as usize;
            (0..len)
                .map(|_| $fn(r))
                .collect::<io::Result<Vec<_>>>()
                .map(CellValue::$variant)
        }};
    }
    match read_u8(r)? {
        0 => Ok(CellValue::Null),
        1 => Ok(CellValue::Int64(i64::from_le_bytes(read_arr(r)?))),
        2 => Ok(CellValue::UInt64(u64::from_le_bytes(read_arr(r)?))),
        3 => Ok(CellValue::Float32(f32::from_le_bytes(read_arr(r)?))),
        4 => Ok(CellValue::Float64(f64::from_le_bytes(read_arr(r)?))),
        5 => Ok(CellValue::Bool(read_u8(r)? != 0)),
        6 => Ok(CellValue::Utf8(read_utf8(r)?)),
        7 => Ok(CellValue::Binary(read_bytes(r)?)),
        8 => Ok(CellValue::Date32(i32::from_le_bytes(read_arr(r)?))),
        9 => Ok(CellValue::TimestampNs(i64::from_le_bytes(read_arr(r)?))),
        10 => Ok(CellValue::Decimal128(i128::from_le_bytes(read_arr(r)?))),
        11 => Ok(CellValue::Decimal256(read_arr(r)?)),
        12 => read_list!(Float32List, |r| read_arr(r).map(f32::from_le_bytes)),
        13 => read_list!(Float64List, |r| read_arr(r).map(f64::from_le_bytes)),
        14 => read_list!(Int64List, |r| read_arr(r).map(i64::from_le_bytes)),
        15 => read_list!(Utf8List, read_utf8),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid cell value tag {other}"),
        )),
    }
}
