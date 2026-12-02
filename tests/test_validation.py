"""Standalone validation needs no execution framework."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from dosho.validation import (
    ParamMeta,
    Policies,
    TypeBinding,
    build_argv,
    build_model,
    compile_cab,
    dtype_to_type,
    parse_document,
)
from dosho.validation.exceptions import CabLoadError, UnsupportedFlavourError
from dosho.validation.modelgen import DtypeError, _UnboundFrameworkDtype


def test_validation_imports_and_formats_without_shinobi():
    script = """
import sys
class Refuse:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "shinobi" or fullname.startswith("shinobi."):
            raise RuntimeError("validation imported the execution framework")
sys.meta_path.insert(0, Refuse())
from dosho.validation import compile_cab, parse_document, build_argv
cab = compile_cab(parse_document("tool", {"command": "tool", "inputs": {"n": {"dtype": "int", "required": True}}}))
assert build_argv(cab, cab.inputs_model(n="4").model_dump()) == ["tool", "--n", "4"]
assert not any(name == "shinobi" or name.startswith("shinobi.") for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_base_catalogue_needs_neither_validation_nor_shinobi():
    script = """
import sys
class Refuse:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"shinobi", "pydantic"}:
            raise RuntimeError("base catalogue imported optional validation or execution")
sys.meta_path.insert(0, Refuse())
import dosho
assert "wsclean" in dosho.list_cabs()
from dosho.registry import get_document
assert "wsclean" in get_document("wsclean")[1]
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_public_model_helpers_support_reusable_inputs():
    model = build_model(
        "RecipeInputs",
        {"iterations": ("int", False, 2)},
        nullable={"iterations": False},
        choices={"iterations": [1, 2, 3]},
    )
    assert model().iterations == 2
    with pytest.raises(ValidationError):
        model(iterations=None)
    with pytest.raises(ValidationError):
        model(iterations=4)
    assert ParamMeta(positional=True).positional
    assert Policies(prefix="-").arg_name("size") == "-size"


def test_standalone_formatter_rejects_code_flavours():
    cab = compile_cab(
        parse_document("tool", {"command": "raise SystemExit()", "flavour": "python-code"})
    )
    with pytest.raises(UnsupportedFlavourError):
        build_argv(cab, {})


def test_flavour_refusal_needs_no_inputs():
    from dosho.validation import (
        UnsupportedFlavourError as Exported,
        is_executable_flavour,
        require_executable_flavour,
    )

    assert Exported is UnsupportedFlavourError
    binary = compile_cab(
        parse_document(
            "tool", {"command": "tool", "inputs": {"n": {"dtype": "int", "required": True}}}
        )
    )
    assert is_executable_flavour(binary)
    require_executable_flavour(binary)

    code = compile_cab(
        parse_document("tool", {"command": "raise SystemExit()", "flavour": "python-code"})
    )
    assert not is_executable_flavour(code)
    with pytest.raises(UnsupportedFlavourError) as checked:
        require_executable_flavour(code)
    with pytest.raises(UnsupportedFlavourError) as formatted:
        build_argv(code, {})
    # One rule, one message: build_argv refuses through the same helper.
    assert str(checked.value) == str(formatted.value)
    assert "'python-code'" in str(checked.value)


def test_generic_length_constraints_and_defaults():
    import pytest
    from pydantic import ValidationError

    from dosho.validation import build_model, compile_cab, parse_document

    cab = compile_cab(
        parse_document(
            "bounded",
            {
                "command": "tool",
                "inputs": {
                    "items": {
                        "dtype": "List[str]",
                        "default": [],
                        "nullable": False,
                        "max_length": 0,
                    }
                },
            },
        )
    )
    assert cab.inputs_model().items == []
    with pytest.raises(ValidationError):
        cab.inputs_model(items=["unsafe"])
    bad = build_model(
        "BadDefault", {"items": ("List[str]", False, ["bad"])}, lengths={"items": {"max_length": 0}}
    )
    with pytest.raises(ValidationError):
        bad()
    for bounds in [{"min_length": -1}, {"max_length": True}, {"min_length": 2, "max_length": 1}]:
        with pytest.raises(ValueError):
            build_model("BadBounds", {"items": ("List[str]", False, [])}, lengths={"items": bounds})


@pytest.mark.parametrize("pol,token", [(["I", "Q"], "I,Q"), ("IQUV", "IQUV")])
def test_wsclean_pol_formats_without_redundant_repeat_hint(pol, token):
    from dosho import registry

    document = registry.get("wsclean").document
    field = document["inputs"]["pol"]
    # The former comma hint was ignored; the cab's normal list separator owns this.
    for parameter in (field, {**field, "policies": {"repeat": ","}}):
        cab = compile_cab(
            parse_document(
                "wsclean_pol",
                {
                    "command": document["command"],
                    "policies": document["policies"],
                    "inputs": {"pol": parameter},
                },
            )
        )
        values = cab.inputs_model(pol=pol).model_dump()
        assert build_argv(cab, values) == ["wsclean", "-pol", token]


def test_simms_list_defaults_validate_and_preserve_complete_argv():
    from dosho import registry

    cab = compile_cab(registry.get("simms"))
    expected_defaults = {
        "direction": ["J2000,0deg,-30deg"],
        "freq0": ["1.4GHz"],
        "dfreq": ["2MHz"],
        "nchan": [1],
    }
    values = cab.inputs_model(msname="example.ms", telescope="meerkat").model_dump()
    checked = cab.inputs_model.model_validate(values)
    for name, expected in expected_defaults.items():
        assert cab.inputs_model.model_fields[name].default == expected
        assert values[name] == expected
        assert getattr(checked, name) == expected
    assert build_argv(cab, values) == [
        "simms",
        "--name",
        "example.ms",
        "--tel",
        "meerkat",
        "--type",
        "casa",
        "--coord-sys",
        "itrf",
        "--direction",
        "J2000,0deg,-30deg",
        "--synthesis",
        "4",
        "--dtime",
        "2",
        "--freq0",
        "1.4GHz",
        "--dfreq",
        "2MHz",
        "--nband",
        "1",
        "--nchan",
        "1",
        "--pol",
        "XX XY YX YY",
        "--feed",
        "perfect X Y",
        "--scan-lag",
        "0",
    ]


@pytest.mark.parametrize(
    "dtype,expected",
    [
        ("Optional[int]", int | None),
        ("optional[int]", int | None),
        ("OPTIONAL[ int ]", int | None),
        ("List[Optional[List[float]]]", list[list[float] | None]),
        ("Union[None, List[float]]", list[float] | None),
        ("Union[int, NoneType]", int | None),
        ("Union[int, null]", int | None),
        ("Tuple[int, Optional[str]]", tuple[int, str | None]),
        ("list:Optional[int]", list[int | None]),
        ("Optional[Optional[int]]", int | None),
        ("Optional[None]", type(None)),
        ("Union[None]", type(None)),
        ("Optional[File]", Path | None),
        # Null spellings are only union arms; a bare dtype keeps the str fallback.
        ("None", str),
        ("null", str),
        ("List[None]", list[str]),
    ],
)
def test_dtype_to_type_optional_and_null_arms(dtype, expected):
    assert dtype_to_type(dtype) == expected


@pytest.mark.parametrize(
    "dtype",
    ["Optional[]", "Optional[ ]", "Optional[int, str]", "Optional[int,]", "Optional[int, ]"],
)
def test_malformed_optional_is_refused(dtype):
    with pytest.raises(DtypeError, match="Optional"):
        dtype_to_type(dtype)
    with pytest.raises(CabLoadError, match="Optional"):
        compile_cab(parse_document("t", {"command": "t", "inputs": {"x": {"dtype": dtype}}}))


def test_optional_framework_dtypes_follow_bindings():
    for dtype in ("Optional[MSv2]", "List[Optional[MSv2]]"):
        with pytest.raises(_UnboundFrameworkDtype):
            dtype_to_type(dtype)
    reserved = {"msv4": TypeBinding(None, error="MSv4 is reserved")}
    for dtype in ("Optional[MSv4]", "List[Optional[MSv4]]"):
        with pytest.raises(DtypeError, match="MSv4"):
            dtype_to_type(dtype, type_bindings=reserved)

    class MSv2:
        pass

    bindings = {"msv2": TypeBinding(MSv2, protect_choices=True)}
    assert dtype_to_type("Optional[MSv2]", type_bindings=bindings) == MSv2 | None
    with pytest.raises(DtypeError, match="choices"):
        build_model(
            "Protected",
            {"ms": ("Optional[MSv2]", True, None)},
            type_bindings=bindings,
            choices={"ms": ["a.ms"]},
        )


def _null_item_cab(spec, **document):
    return compile_cab(
        parse_document(
            "t",
            {
                "command": "t",
                "inputs": {"x": spec},
                "input_patterns": [
                    {"separator": "-", "segments": [{"regex": ".+?"}, {"attrs": {"vals": {}}}]}
                ],
                **document,
            },
        )
    )


@pytest.mark.parametrize(
    "spec",
    [
        {"dtype": "List[Optional[float]]"},
        {"dtype": "List[Optional[float]]", "default": [1.0, None]},
        {"dtype": "List[Optional[List[float]]]"},
        {"dtype": "List[List[Optional[float]]]"},
        {"dtype": "Tuple[int, Optional[int]]"},
        {"dtype": "Optional[List[Union[int, None]]]"},
        {"dtype": "List[Optional[int]]", "policies": {"repeat": "list"}},
        {"dtype": "List[Optional[int]]", "policies": {"positional": True}},
    ],
)
def test_binary_cab_refuses_null_items_on_the_command_line(spec):
    # Refused when the cab loads, not at run time after the step is prepared.
    with pytest.raises(CabLoadError, match="'x' is passed to the command line"):
        _null_item_cab(spec)


@pytest.mark.parametrize(
    "spec,document",
    [
        ({"dtype": "List[Optional[int]]", "pass_to_command": False}, {}),
        ({"dtype": "List[Optional[int]]"}, {"flavour": "python-code"}),
        ({"dtype": "Optional[List[int]]"}, {}),
        ({"dtype": "Tuple[int, Optional[int]]", "pass_to_command": False}, {}),
    ],
)
def test_null_items_allowed_off_the_command_line(spec, document):
    cab = _null_item_cab(spec, **document)
    assert "x" in cab.inputs_model.model_fields


def test_output_side_pass_to_command_exempts_a_dual_declared_input():
    from dosho.validation.compiler import _check_static

    # build_argv reads the merged input/output metadata, so the load-time
    # check must too: the output side keeps this name off the command line.
    spec = parse_document(
        "t",
        {
            "command": "t",
            "inputs": {"x": {"dtype": "List[Optional[int]]"}},
            "outputs": {"x": {"dtype": "List[Optional[int]]", "pass_to_command": False}},
        },
    )
    assert _check_static(spec) == []
    cab = compile_cab(spec)
    assert cab.field_meta["x"].pass_to_command is False
    assert build_argv(cab, cab.inputs_model(x=[1, None]).model_dump()) == ["t"]


def test_static_check_refuses_null_items_on_the_command_line():
    from dosho.validation.compiler import _check_static

    spec = parse_document(
        "t", {"command": "t", "inputs": {"x": {"dtype": "List[Optional[int]]", "required": True}}}
    )
    with pytest.raises(CabLoadError, match="'x' is passed to the command line"):
        _check_static(spec)


def test_argv_refuses_null_items_that_bypass_the_schema():
    cab = _null_item_cab({"dtype": "List[int]"})
    # Pattern values have no compiled type, and a resolved dict need not be
    # validated, so argv formatting still refuses a null item itself.
    with pytest.raises(ValueError, match="'g-vals' holds a null list item"):
        build_argv(cab, {"x": None, "g-vals": [1, None]})
    with pytest.raises(ValueError, match="'x' holds a null list item"):
        build_argv(cab, {"x": [1, [2, None]]})
    # A null value (as opposed to a null item) is still simply omitted.
    assert build_argv(cab, {"x": None, "g-vals": None}) == ["t"]
    assert build_argv(cab, {"x": [1, 2], "g-vals": [3]}) == ["t", "--x", "1,2", "--g-vals", "3"]


def _single_input(spec):
    return compile_cab(parse_document("t", {"command": "t", "inputs": {"x": spec}})).inputs_model


def test_optional_nullability_is_separate_from_presence():
    required = _single_input({"dtype": "Optional[int]", "required": True})
    field = required.model_fields["x"]
    assert field.annotation == int | None
    assert field.is_required()
    assert required(x=None).x is None
    with pytest.raises(ValidationError):
        required()

    defaulted = _single_input({"dtype": "Optional[int]", "default": 3})
    assert defaulted.model_fields["x"].annotation == int | None
    assert defaulted().x == 3


def test_nullable_items_inside_a_non_nullable_list():
    model = _single_input(
        {
            "dtype": "List[Optional[List[float]]]",
            "nullable": False,
            "default": [],
            "pass_to_command": False,
        }
    )
    assert model(x=[[1.0], None]).x == [[1.0], None]
    with pytest.raises(ValidationError):
        model(x=None)


@pytest.mark.parametrize("dtype", ["Optional[int]", "Union[int, None]"])
def test_nullable_false_conflicts_with_nullable_dtype(dtype):
    with pytest.raises(ValueError, match="nullable: false"):
        build_model("Conflict", {"x": (dtype, True, None)}, nullable={"x": False})
    with pytest.raises(CabLoadError, match="nullable: false"):
        _single_input({"dtype": dtype, "nullable": False, "required": True})


def test_optional_choices_keep_null():
    model = _single_input({"dtype": "Optional[str]", "required": True, "choices": ["a", "b"]})
    assert model.model_fields["x"].annotation == Literal["a", "b"] | None
    assert model(x=None).x is None
    assert model(x="a").x == "a"
    with pytest.raises(ValidationError):
        model(x="c")


@pytest.mark.parametrize("dtype", ["Optional[None]", "Union[None]"])
def test_null_only_dtype_keeps_null_under_choices(dtype):
    model = _single_input({"dtype": dtype, "required": True, "choices": [1]})
    assert model.model_fields["x"].annotation == Literal[1] | None
    assert model(x=None).x is None
    assert model(x=1).x == 1


def test_optional_string_pattern_and_lengths():
    # string_pattern needs a plain str dtype; constrain_string is unchanged.
    with pytest.raises(ValueError, match="string_pattern"):
        _single_input({"dtype": "Optional[str]", "string_pattern": "^a"})
    model = _single_input({"dtype": "Optional[List[str]]", "max_length": 1})
    assert model(x=["a"]).x == ["a"]
    assert model(x=None).x is None
    with pytest.raises(ValidationError):
        model(x=["a", "b"])
