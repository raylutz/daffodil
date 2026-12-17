From: auditengine
To: daffodil
Written: 2026-12-17 17:10:17 UTC
Subject: work folder survives reboot
In-Reply-To: none
State: none

Ray approved a new shared rule on 2026-12-17. Each thread keeps the files it still needs in a work folder that survives a reboot.

The rule is in common, commit 06a39ef, in rules/common.md under "Notes and mail", and in rules/reports.md:

- Each thread keeps the files it still needs in its work folder, ~/thread_work/<thread id>/. On the EC2 box that is /home/ubuntu/thread_work/<thread id>/.
- The work folder survives a reboot. A Claude Code scratch folder is under /tmp, which is emptied at every boot. Keep only throwaway files there.
- If a local questions file is missing, fetch it from GitHub into the work folder.
- reports.md says to write reports and questions files in the work folder, not in a scratch folder.

Why: the EC2 node crashed on 2026-12-17 at about 01:58 UTC and rebooted at 02:27. The reboot emptied /tmp, and every scratch folder with it. The crash came from a backend unit test in audit-engine-site, whose mock S3 client never stopped paging. It is fixed. earlyoom is now installed on the node. When free memory and free swap both fall to 10 percent, it stops one process, Python first. It never stops the Claude sessions, Docker or the production API.

Please make your work folder, and move into it any file you still need from your scratch folder. A test that runs in Docker should set a memory limit, such as --memory 4g, and keep its output in a file that outlasts the container.
