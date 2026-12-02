# Ansible Cluster Provisioning & Hardening

Idempotent Ansible playbook for provisioning and hardening a heterogeneous Beowulf 1F1B cluster over standard Gigabit Ethernet—eliminating brittle golden disk images across mismatched hardware.

## What It Configures

1. **OS & Security Updates**: Installs `nfs-common`, `ufw`, `openssh-server`, `python3-venv`, and enables unattended security upgrades.
2. **Static Host Resolution**: Populates `/etc/hosts` across all nodes.
3. **Least-Privilege SSH**: Creates the `beowulf` service user, distributes `ed25519` keys from the head node, and disables SSH password authentication.
4. **Subnet-Isolated Firewall (`ufw`)**: Denies incoming traffic by default and allows SSH (`22`), ZeroMQ tensor ports (`5550:5564/tcp`), and NFS (`2049/tcp`, `111`) strictly from `cluster_cidr`.
5. **NFS `/shared` & CPU PyTorch**: Exports `/shared` (`no_subtree_check`) from the head node, mounts it on all workers, syncs the repository to `/shared/pipe1f1b`, and installs CPU-only PyTorch + `requirements.txt` into `/shared/venv`.

## Usage

```bash
cd ansible
ansible-playbook playbook.yml
```

To use an isolated `10.0.0.0/24` lab switch instead of `192.168.1.0/24`:

```bash
ansible-playbook playbook.yml -e "cluster_cidr=10.0.0.0/24"
```

## Adding a New Donated Node

1. Append the new machine's hostname and IP under `[workers]` in `inventory.ini`.
2. Re-run `ansible-playbook playbook.yml`.
3. Append its stage entry to `config_4node.json` (or a new config) and launch with `launch_cluster_4node.sh`.
