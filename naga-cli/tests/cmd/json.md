## --format json

```console
$ naga tests/in/compute.wgsl --format json
{
  "version": 1,
  "success": true,
  "diagnostics": [],
  "reflection": {
    "types": [],
    "resources": [],
    "overrides": [],
    "entryPoints": [
      {
        "name": "main",
        "stage": "Compute",
        "inputs": [],
        "outputs": [],
        "resources": [],
        "samplingPairs": [],
        "workgroupSize": [
          1,
          1,
          1
        ],
        "workgroupSizeFromOverrides": [
          false,
          false,
          false
        ],
        "workgroupStorageSize": 0,
        "dualSourceBlending": false,
        "taskPayloadSize": null,
        "meshInfo": null,
        "immediateUsage": {
          "Valid": {
            "slots": 0,
            "size": 0
          }
        },
        "rayTracingPayload": null
      }
    ]
  }
}

$ naga tests/in/tri.wgsl --format json
{
  "version": 1,
  "success": true,
  "diagnostics": [],
  "reflection": {
    "types": [
      {
        "name": null,
        "size": 16,
        "align": 16,
        "inner": {
          "vector": {
            "size": "Quad",
            "scalar": {
              "kind": "Float",
              "width": 4
            }
          }
        }
      },
      {
        "name": null,
        "size": 4,
        "align": 4,
        "inner": {
          "scalar": {
            "kind": "Uint",
            "width": 4
          }
        }
      }
    ],
    "resources": [
      {
        "name": "tint",
        "binding": {
          "group": 0,
          "binding": 0
        },
        "space": "Uniform",
        "ty": 0,
        "kind": {
          "buffer": {
            "minBindingSize": 16
          }
        },
        "bindingArraySize": null
      }
    ],
    "overrides": [],
    "entryPoints": [
      {
        "name": "vs_main",
        "stage": "Vertex",
        "inputs": [
          {
            "builtIn": {
              "name": "i",
              "builtIn": "VertexIndex",
              "ty": {
                "scalar": {
                  "kind": "Uint",
                  "width": 4
                }
              },
              "arraySize": null
            }
          }
        ],
        "outputs": [
          {
            "builtIn": {
              "name": null,
              "builtIn": {
                "Position": {
                  "invariant": false
                }
              },
              "ty": {
                "vector": {
                  "size": "Quad",
                  "scalar": {
                    "kind": "Float",
                    "width": 4
                  }
                }
              },
              "arraySize": null
            }
          }
        ],
        "resources": [],
        "samplingPairs": [],
        "workgroupSize": [
          0,
          0,
          0
        ],
        "workgroupSizeFromOverrides": [
          false,
          false,
          false
        ],
        "workgroupStorageSize": 0,
        "dualSourceBlending": false,
        "taskPayloadSize": null,
        "meshInfo": null,
        "immediateUsage": {
          "Valid": {
            "slots": 0,
            "size": 0
          }
        },
        "rayTracingPayload": null
      },
      {
        "name": "fs_main",
        "stage": "Fragment",
        "inputs": [],
        "outputs": [
          {
            "location": {
              "name": null,
              "location": 0,
              "ty": {
                "vector": {
                  "size": "Quad",
                  "scalar": {
                    "kind": "Float",
                    "width": 4
                  }
                }
              },
              "interpolation": "Perspective",
              "sampling": "Center",
              "perPrimitive": false,
              "blendSrc": null
            }
          }
        ],
        "resources": [
          0
        ],
        "samplingPairs": [],
        "workgroupSize": [
          0,
          0,
          0
        ],
        "workgroupSizeFromOverrides": [
          false,
          false,
          false
        ],
        "workgroupStorageSize": 0,
        "dualSourceBlending": false,
        "taskPayloadSize": null,
        "meshInfo": null,
        "immediateUsage": {
          "Valid": {
            "slots": 0,
            "size": 0
          }
        },
        "rayTracingPayload": null
      }
    ]
  }
}

$ naga tests/in/resources.wgsl --format json
{
  "version": 1,
  "success": true,
  "diagnostics": [],
  "reflection": {
    "types": [
      {
        "name": null,
        "size": 4,
        "align": 4,
        "inner": {
          "scalar": {
            "kind": "Float",
            "width": 4
          }
        }
      },
      {
        "name": null,
        "size": 16,
        "align": 16,
        "inner": {
          "vector": {
            "size": "Quad",
            "scalar": {
              "kind": "Float",
              "width": 4
            }
          }
        }
      },
      {
        "name": null,
        "size": 4,
        "align": 4,
        "inner": {
          "array": {
            "base": 0,
            "size": "dynamic",
            "stride": 4
          }
        }
      }
    ],
    "resources": [
      {
        "name": "u",
        "binding": {
          "group": 0,
          "binding": 0
        },
        "space": "Uniform",
        "ty": 1,
        "kind": {
          "buffer": {
            "minBindingSize": 16
          }
        },
        "bindingArraySize": null
      },
      {
        "name": "s",
        "binding": {
          "group": 0,
          "binding": 1
        },
        "space": {
          "Storage": {
            "access": "LOAD"
          }
        },
        "ty": 2,
        "kind": {
          "buffer": {
            "minBindingSize": 4
          }
        },
        "bindingArraySize": null
      }
    ],
    "overrides": [
      {
        "name": "scale",
        "id": null,
        "ty": 0,
        "hasDefault": true
      }
    ],
    "entryPoints": [
      {
        "name": "main",
        "stage": "Fragment",
        "inputs": [],
        "outputs": [
          {
            "location": {
              "name": null,
              "location": 0,
              "ty": {
                "vector": {
                  "size": "Quad",
                  "scalar": {
                    "kind": "Float",
                    "width": 4
                  }
                }
              },
              "interpolation": "Perspective",
              "sampling": "Center",
              "perPrimitive": false,
              "blendSrc": null
            }
          }
        ],
        "resources": [
          0,
          1
        ],
        "samplingPairs": [],
        "workgroupSize": [
          0,
          0,
          0
        ],
        "workgroupSizeFromOverrides": [
          false,
          false,
          false
        ],
        "workgroupStorageSize": 0,
        "dualSourceBlending": false,
        "taskPayloadSize": null,
        "meshInfo": null,
        "immediateUsage": {
          "Valid": {
            "slots": 0,
            "size": 0
          }
        },
        "rayTracingPayload": null
      }
    ]
  }
}

```
