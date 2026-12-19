# Provenance

- Native serial min-sum was implemented to reproduce the serial algorithm of [ldpc](https://github.com/quantumgizmos/ldpc) 2.4.1. The tests use ldpc as a reference.
- The BB memory circuit follows Bravyi et al., Nature 627, 778 (2024).
- The native Relay-BP implementation follows the [Relay-BP paper](https://arxiv.org/abs/2506.01779). The [IBM relay-bp 0.2.2 Rust implementation](https://pypi.org/project/relay-bp/0.2.2/) (Apache-2.0) was consulted to check the numerical conventions and is used in optional reference tests. No upstream Relay-BP source or binary is included.

FEED is distributed under the [MIT license](../LICENSE).
