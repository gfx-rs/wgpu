## --bulk-validate

```console
$ naga --bulk-validate tests/in/compute.wgsl tests/in/frag.wgsl

$ naga --bulk-validate tests/in/compute.wgsl tests/in/parse-error.wgsl
? 1
Error validating tests/in/parse-error.wgsl:
Could not parse WGSL:
error: expected identifier, found "{"
  ┌─ tests/in/parse-error.wgsl:1:7
  │
1 │ fn f( {
  │       ^ expected identifier


error: Validation failed for the following inputs:
  tests/in/parse-error.wgsl


$ naga --bulk-validate --format json tests/in/compute.wgsl
? 1
error: `--format json` is not supported with `--bulk-validate`

```
