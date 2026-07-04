#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0
"""Classify extracted Rust `as` cast records into taxonomy groups.

Input CSV must include at least:
  file,line,col,crate,source_type,target_type,source

Output keeps all original columns and appends:
    group,class,subclass,is_macro
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


SIGNED_INTS = {"i8", "i16", "i32", "i64", "i128", "isize"}
UNSIGNED_INTS = {"u8", "u16", "u32", "u64", "u128", "usize"}
ALL_INTS = SIGNED_INTS | UNSIGNED_INTS

INT_BITS = {
    "i8": 8,
    "i16": 16,
    "i32": 32,
    "i64": 64,
    "i128": 128,
    "u8": 8,
    "u16": 16,
    "u32": 32,
    "u64": 64,
    "u128": 128,
}


def normalize_type(type_name: str) -> str:
    return type_name.strip()


def is_int(type_name: str) -> bool:
    return normalize_type(type_name) in ALL_INTS


def is_signed_int(type_name: str) -> bool:
    return normalize_type(type_name) in SIGNED_INTS


def is_unsigned_int(type_name: str) -> bool:
    return normalize_type(type_name) in UNSIGNED_INTS


def is_pointer(type_name: str) -> bool:
    t = normalize_type(type_name)
    return "*const" in t or "*mut" in t


def is_reference(type_name: str) -> bool:
    t = normalize_type(type_name)
    return t.startswith("&")


def type_bits(type_name: str) -> int | None:
    return INT_BITS.get(normalize_type(type_name))


def split_as_sides(source_code: str) -> tuple[str, str]:
    """Split source text into (left, right) by the last standalone `as`."""
    matches = list(re.finditer(r"\bas\b", source_code))
    if not matches:
        return "", ""
    m = matches[-1]
    return source_code[: m.start()].strip(), source_code[m.end() :].strip()


def has_ffi_alias_keyword(text: str) -> bool:
    patterns = (
        r"\bbindings?::",
        r"\bffi::",
        r"\buapi::",
        r"\bc_[A-Za-z0-9_]*\b",
        r"\b[A-Za-z_][A-Za-z0-9_]*_t\b",
    )
    return any(re.search(pat, text) for pat in patterns)


def is_widening(src: str, dst: str) -> bool:
    src_n = normalize_type(src)
    dst_n = normalize_type(dst)

    if src_n in {"u8", "u16"} and dst_n == "usize":
        return True
    if src_n in {"i8", "i16"} and dst_n == "isize":
        return True

    if src_n == "usize" and dst_n == "u128":
        return True
    if src_n == "isize" and dst_n == "i128":
        return True

    src_bits = type_bits(src_n)
    dst_bits = type_bits(dst_n)
    if src_bits is None or dst_bits is None:
        return False
    if is_signed_int(src_n) != is_signed_int(dst_n):
        return False
    return dst_bits > src_bits


def is_truncating(src: str, dst: str) -> bool:
    src_n = normalize_type(src)
    dst_n = normalize_type(dst)

    if src_n == "usize" and dst_n in {"u8", "u16"}:
        return True
    if src_n == "isize" and dst_n in {"i8", "i16"}:
        return True

    src_bits = type_bits(src_n)
    dst_bits = type_bits(dst_n)
    if src_bits is None or dst_bits is None:
        return False
    if is_signed_int(src_n) != is_signed_int(dst_n):
        return False
    return dst_bits < src_bits


def classification(
    group: str, class_name: str, subclass: str = ""
) -> tuple[str, str, str]:
    return group, class_name, subclass


def classify_row(
    source_type: str, target_type: str, source_code: str
) -> tuple[str, str, str]:
    src = normalize_type(source_type)
    dst = normalize_type(target_type)
    left, right = split_as_sides(source_code)

    src_ref = is_reference(src)
    src_ptr = is_pointer(src)
    dst_ptr = is_pointer(dst)
    src_int = is_int(src)
    dst_int = is_int(dst)

    if re.search(r"\bas\s+_\b", source_code):
        return classification("misc", "as_underscore")

    # Pointer groups.
    if (src_ptr or dst_ptr) and ("c_void" in src or "c_void" in dst):
        if "c_void" in dst and dst_ptr:
            return classification("pointer", "ptr_ffi_c_void", "to_c_void_ptr")
        if "c_void" in src and src_ptr:
            return classification("pointer", "ptr_ffi_c_void", "from_c_void_ptr")
        return classification("pointer", "ptr_ffi_c_void")
    if (src_ptr or dst_ptr) and ("[" in src or "[" in dst):
        return classification("pointer", "ptr_element_reinterpret")
    if src_ptr and dst_ptr:
        return classification("pointer", "ptr_reinterpret")
    if src_ref and dst_ptr:
        return classification("pointer", "ref_to_ptr")
    if dst_ptr and src_int:
        return classification("pointer", "int_to_ptr")
    if src_ptr and dst_int:
        return classification("pointer", "ptr_to_int")

    # FFI group.
    if has_ffi_alias_keyword(left) or has_ffi_alias_keyword(right):
        return classification("ffi", "ffi_int_alias")

    # Primitive integer groups.
    if src == dst:
        return classification("primitive_integer", "identity")

    if (
        src_int
        and dst_int
        and (
            (is_signed_int(src) and is_unsigned_int(dst))
            or (is_unsigned_int(src) and is_signed_int(dst))
        )
    ):
        if {src, dst} == {"usize", "isize"}:
            return classification("primitive_integer", "int_sign_change", "usize_isize")
        if is_signed_int(src) and is_unsigned_int(dst):
            return classification(
                "primitive_integer", "int_sign_change", "int_sign_to_unsign"
            )
        if is_unsigned_int(src) and is_signed_int(dst):
            return classification(
                "primitive_integer", "int_sign_change", "int_unsign_to_sign"
            )
        return classification("primitive_integer", "int_sign_change")

    if (src, dst) in {
        ("usize", "u32"),
        ("usize", "u64"),
        ("u32", "usize"),
        ("u64", "usize"),
        ("isize", "i32"),
        ("isize", "i64"),
        ("i32", "isize"),
        ("i64", "isize"),
    }:
        platform_width_subclass = {
            ("usize", "u32"): "usize_to_u32",
            ("usize", "u64"): "usize_to_u64",
            ("u32", "usize"): "u32_to_usize",
            ("u64", "usize"): "u64_to_usize",
        }.get((src, dst), "int_platform_width_others")
        return classification(
            "primitive_integer", "int_platform_width", platform_width_subclass
        )

    if src_int and dst_int and is_widening(src, dst):
        return classification("primitive_integer", "int_widening")

    if src_int and dst_int and is_truncating(src, dst):
        return classification("primitive_integer", "int_truncating")

    # Misc.
    if src_int and dst == "char":
        return classification("misc", "int_to_char")

    if src == "bool" and dst_int:
        return classification("misc", "bool_to_int")

    if src != "" and (not src_int) and dst_int:
        return classification("misc", "enum_to_int")

    return classification("misc", "others")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify extracted as-cast CSV records."
    )
    parser.add_argument("input_csv", help="Path to extracted CSV")
    parser.add_argument(
        "-o",
        "--output",
        help="Output CSV path (default: <input_stem>_classified.csv)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input_csv)
    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_classified.csv")
    )

    required_cols = {"source_type", "target_type", "source"}

    with input_path.open("r", newline="", encoding="utf-8") as f_in:
        reader = csv.DictReader(f_in)
        if not reader.fieldnames:
            raise SystemExit("Input CSV has no header")

        missing = sorted(required_cols - set(reader.fieldnames))
        if missing:
            raise SystemExit(f"Missing required columns: {', '.join(missing)}")

        output_fields = [
            field
            for field in reader.fieldnames
            if field not in {"category", "group", "class", "subclass", "is_macro"}
        ]
        output_fields.extend(["group", "class", "subclass", "is_macro"])

        with output_path.open("w", newline="", encoding="utf-8") as f_out:
            writer = csv.DictWriter(f_out, fieldnames=output_fields)
            writer.writeheader()

            for row in reader:
                src_type = row.get("source_type", "")
                dst_type = row.get("target_type", "")
                source_code = row.get("source", "")

                group, class_name, subclass = classify_row(
                    src_type, dst_type, source_code
                )
                row["group"] = group
                row["class"] = class_name
                row["subclass"] = subclass
                row["is_macro"] = "True" if "$" in source_code else "False"
                writer.writerow(row)

    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
