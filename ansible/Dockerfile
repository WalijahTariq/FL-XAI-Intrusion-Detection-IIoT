# Ansible control node in a container, so the playbook runs the same way on
# Windows (Docker Desktop), Linux and AWS EC2. It talks to the host's Docker
# engine through the mounted socket (see compose.yaml, profile "ops").
FROM python:3.12-slim

# Docker CLI, needed by the community.docker.docker connection plugin
COPY --from=docker:27-cli /usr/local/bin/docker /usr/local/bin/docker

RUN pip install --no-cache-dir "ansible-core>=2.17,<2.19" \
 && ansible-galaxy collection install community.docker

WORKDIR /ansible
CMD ["ansible-playbook", "-i", "inventory.ini", "install_monitoring.yml"]
