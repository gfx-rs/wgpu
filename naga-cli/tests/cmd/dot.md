## --dot-cfg-only

```console
$ naga tests/in/tri.wgsl - --output-kind dot
digraph Module {
	subgraph cluster_globals {
		label="Globals"
		g0 [ shape=hexagon label="[0] Uniform/'tint'" ]
	}
	subgraph cluster_ep0 {
		label="Vertex/'vs_main'"
		node [ style=filled ]
		ep0_e0 [ color="#8dd3c7" label="[0] Argument[0]" ]
		ep0_e1 [ color="#bebada" label="[1] Convert<Float,4>" ]
		ep0_e0 -> ep0_e1 [ label="" ]
		ep0_e2 [ fillcolor="#ffffb3" label="[2] Literal" ]
		ep0_e3 [ fillcolor="#ffffb3" label="[3] Literal" ]
		ep0_e4 [ fillcolor="#ffffb3" label="[4] Literal" ]
		ep0_e5 [ color="#bebada" label="[5] Compose" ]
		{ ep0_e1 ep0_e2 ep0_e3 ep0_e4 } -> ep0_e5
		ep0_s0 [ shape=square label="Root" ]
		ep0_s1 [ shape=square label="Emit" ]
		ep0_s2 [ shape=square label="Emit" ]
		ep0_s3 [ shape=square label="Return" ]
		ep0_s0 -> ep0_s1 [ arrowhead=tee label="" ]
		ep0_s1 -> ep0_s2 [ arrowhead=tee label="" ]
		ep0_s2 -> ep0_s3 [ arrowhead=tee label="" ]
		ep0_e5 -> ep0_s3 [ label="value" ]
		ep0_s1 -> ep0_e1 [ style=dotted ]
		ep0_s2 -> ep0_e5 [ style=dotted ]
	}
	subgraph cluster_ep1 {
		label="Fragment/'fs_main'"
		node [ style=filled ]
		ep1_e0 [ fillcolor="#ffffb3" label="[0] Global" ]
		g0 -> ep1_e0 [fillcolor=gray]
		ep1_e1 [ fillcolor="#fb8072" label="[1] Load" ]
		ep1_e0 -> ep1_e1 [ label="pointer" ]
		ep1_s0 [ shape=square label="Root" ]
		ep1_s1 [ shape=square label="Emit" ]
		ep1_s2 [ shape=square label="Return" ]
		ep1_s0 -> ep1_s1 [ arrowhead=tee label="" ]
		ep1_s1 -> ep1_s2 [ arrowhead=tee label="" ]
		ep1_e1 -> ep1_s2 [ label="value" ]
		ep1_s1 -> ep1_e1 [ style=dotted ]
	}
}

$ naga --dot-cfg-only tests/in/tri.wgsl - --output-kind dot
digraph Module {
	subgraph cluster_ep0 {
		label="Vertex/'vs_main'"
		node [ style=filled ]
		ep0_s0 [ shape=square label="Root" ]
		ep0_s1 [ shape=square label="Emit" ]
		ep0_s2 [ shape=square label="Emit" ]
		ep0_s3 [ shape=square label="Return" ]
		ep0_s0 -> ep0_s1 [ arrowhead=tee label="" ]
		ep0_s1 -> ep0_s2 [ arrowhead=tee label="" ]
		ep0_s2 -> ep0_s3 [ arrowhead=tee label="" ]
	}
	subgraph cluster_ep1 {
		label="Fragment/'fs_main'"
		node [ style=filled ]
		ep1_s0 [ shape=square label="Root" ]
		ep1_s1 [ shape=square label="Emit" ]
		ep1_s2 [ shape=square label="Return" ]
		ep1_s0 -> ep1_s1 [ arrowhead=tee label="" ]
		ep1_s1 -> ep1_s2 [ arrowhead=tee label="" ]
	}
}

```
