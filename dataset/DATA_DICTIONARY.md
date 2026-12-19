# Data dictionary: Edge-IIoTset (ML file)

Source: Ferrag *et al.*, "Edge-IIoTset: A New Comprehensive Realistic Cyber
Security Dataset of IoT and IIoT Applications for Centralized and Federated
Learning", *IEEE Access* 10 (2022). File `ML-EdgeIIoT-dataset.csv`:
**157,800 rows, 63 columns**, committed here as
`ML-EdgeIIoT-dataset.csv.gz`.

## Labels

| Column | Meaning |
|---|---|
| `Attack_label` | 0 = normal, 1 = attack (not used: the task is multi-class) |
| `Attack_type` | Traffic class (the prediction target) |

| Class (raw) | Raw rows | Rows after cleaning | Note |
|---|---|---|---|
| Normal | 24,301 | 24,301 |  |
| DDoS_UDP | 14,498 | 14,498 |  |
| DDoS_ICMP | 14,090 | 14,090 |  |
| Ransomware | 10,925 | 10,925 | relabelled **Zero_Day** |
| DDoS_HTTP | 10,561 | 10,561 |  |
| SQL_injection | 10,311 | 10,311 |  |
| Uploading | 10,269 | 10,269 |  |
| DDoS_TCP | 10,247 | 10,247 |  |
| Backdoor | 10,195 | 10,195 |  |
| Vulnerability_scanner | 10,076 | 10,076 |  |
| Port_Scanning | 10,071 | 10,071 |  |
| XSS | 10,052 | 10,052 |  |
| Password | 9,989 | 9,989 |  |
| MITM | 1,214 | — | dropped (too few rows) |
| Fingerprinting | 1,001 | — | dropped (too few rows) |

After cleaning: **155,585 rows, 13 classes**.

## The 45 model features

Identifier, address, payload and time-stamp columns (IP addresses, ports used as
identifiers, raw payloads, frame times) are dropped as in the paper; the list is
`DROP_COLUMNS` in `src/config.py`. Every remaining feature is standardised
(z-score); text features are label-encoded first.

| Feature | Protocol | Type | Meaning |
|---|---|---|---|
| `arp.opcode` | ARP | number | ARP operation (1 = request, 2 = reply) |
| `arp.hw.size` | ARP | number | ARP hardware address size |
| `icmp.checksum` | ICMP | number | ICMP checksum |
| `icmp.seq_le` | ICMP | number | ICMP sequence number (little-endian) |
| `icmp.transmit_timestamp` | ICMP | number | ICMP transmit timestamp |
| `icmp.unused` | ICMP | number | ICMP unused field |
| `http.content_length` | HTTP | number | HTTP body size (bytes) |
| `http.request.method` | HTTP | text (label-encoded) | HTTP method (GET, POST, ...) |
| `http.request.version` | HTTP | text (label-encoded) | HTTP version (HTTP/1.1, ...) |
| `http.response` | HTTP | number | 1 if the packet is an HTTP response |
| `http.tls_port` | HTTP | number | TLS port used by HTTP |
| `tcp.ack` | TCP | number | TCP acknowledgement number (relative) |
| `tcp.ack_raw` | TCP | number | TCP acknowledgement number (raw) |
| `tcp.checksum` | TCP | number | TCP checksum |
| `tcp.connection.fin` | TCP | number | TCP FIN (connection close) flag set |
| `tcp.connection.rst` | TCP | number | TCP RST (reset) flag set |
| `tcp.connection.syn` | TCP | number | TCP SYN (connection attempt) flag set |
| `tcp.connection.synack` | TCP | number | TCP SYN-ACK flag set |
| `tcp.dstport` | TCP | number | TCP destination port |
| `tcp.flags` | TCP | number | TCP flags (bit field) |
| `tcp.flags.ack` | TCP | number | TCP ACK flag set |
| `tcp.len` | TCP | number | TCP payload length |
| `tcp.seq` | TCP | number | TCP sequence number |
| `udp.port` | UDP | number | UDP port |
| `udp.stream` | UDP | number | UDP stream index |
| `udp.time_delta` | UDP | number | Time since previous packet in the UDP stream |
| `dns.qry.name.len` | DNS | number | Length of the DNS query name |
| `dns.qry.qu` | DNS | number | DNS 'QU' (unicast response) bit |
| `dns.qry.type` | DNS | number | DNS query type (A, AAAA, ...) |
| `dns.retransmission` | DNS | number | DNS retransmission flag |
| `dns.retransmit_request` | DNS | number | DNS retransmitted request flag |
| `dns.retransmit_request_in` | DNS | number | Frame of the original DNS request |
| `mqtt.conack.flags` | MQTT | number | MQTT CONNACK flags |
| `mqtt.conflag.cleansess` | MQTT | number | MQTT clean-session flag |
| `mqtt.conflags` | MQTT | number | MQTT connect flags |
| `mqtt.hdrflags` | MQTT | number | MQTT header flags |
| `mqtt.len` | MQTT | number | MQTT message length |
| `mqtt.msgtype` | MQTT | number | MQTT message type (CONNECT, PUBLISH, ...) |
| `mqtt.proto_len` | MQTT | number | MQTT protocol name length |
| `mqtt.protoname` | MQTT | text (label-encoded) | MQTT protocol name ('MQTT' or absent) |
| `mqtt.topic_len` | MQTT | number | MQTT topic length |
| `mqtt.ver` | MQTT | number | MQTT protocol version |
| `mbtcp.len` | Modbus/TCP | number | Modbus/TCP length |
| `mbtcp.trans_id` | Modbus/TCP | number | Modbus/TCP transaction id |
| `mbtcp.unit_id` | Modbus/TCP | number | Modbus/TCP unit id |

## The "0" / "0.0" artifact

The raw file writes an absent field as the text `0` in normal traffic and `0.0`
in attack traffic. Text features then reveal the label. The fix
(`FIX_ABSENCE_ARTIFACT = True`, `preprocessing.fix_absence_artifact`) writes
both as `0`. See NOVELTY.md and the paper, Section IV.

## Preprocessing

- Code: `src/preprocessing.py` (cleaning, artifact fix, encoding, scaling) and
  `src/balancing.py` (SMOTE).
- Script: `python dataset/preprocess.py` writes the cleaned, encoded and scaled
  table to `outputs/processed_dataset.csv.gz` (add `--fix-artifact` for the
  leak-free version).
