(function () {
  "use strict";

  function setText(id, text) {
    var node = document.getElementById(id);
    if (node) {
      node.textContent = text;
    }
  }

  function showBlock(blockId, visible) {
    var block = document.getElementById(blockId);
    if (block) {
      block.hidden = !visible;
    }
  }

  function pageUrl(page) {
    return "/textbook/page/" + encodeURIComponent(String(page));
  }

  function zommerUrl(page) {
    return "/zommer/page/" + encodeURIComponent(String(page));
  }

  function ontologyUrl(uri) {
    return "/ontology?uri=" + encodeURIComponent(uri);
  }

  function appendLink(parent, href, text) {
    var link = document.createElement("a");
    link.href = href;
    link.textContent = text;
    parent.appendChild(link);
  }

  var RICH_TEXT_RE =
    /(https?:\/\/example\.org\/chemistry#[A-Za-z0-9_.-]+)|((?:стр\.?|страница|с\.)\s*(\d+))/gi;

  function setRichText(id, text) {
    var node = document.getElementById(id);
    if (!node) {
      return;
    }
    node.textContent = "";
    var value = String(text || "");
    var lastIndex = 0;
    var match;
    RICH_TEXT_RE.lastIndex = 0;
    while ((match = RICH_TEXT_RE.exec(value)) !== null) {
      if (!match[1]) {
        var before = match.index > 0 ? value.charAt(match.index - 1) : "";
        if (/[А-Яа-яЁёA-Za-z]/.test(before)) {
          continue;
        }
      }
      if (match.index > lastIndex) {
        node.appendChild(document.createTextNode(value.slice(lastIndex, match.index)));
      }
      if (match[1]) {
        appendLink(node, ontologyUrl(match[1]), match[1]);
      } else {
        appendLink(node, pageUrl(match[3]), match[2]);
      }
      lastIndex = match.index + match[0].length;
    }
    if (lastIndex < value.length) {
      node.appendChild(document.createTextNode(value.slice(lastIndex)));
    }
  }

  function setAnswerMeta(data) {
    var node = document.getElementById("answer-meta");
    if (!node) {
      return;
    }
    node.textContent = "";
    var parts = [];
    if (typeof data.elapsed_seconds === "number") {
      parts.push("Время: " + data.elapsed_seconds + " с");
    }
    if (data.fallback) {
      parts.push(
        data.llm_backend && data.llm_backend !== "none"
          ? "Резервный режим: внешняя LLM не ответила, ответ собран из проверенных цитат"
          : "Резервный режим: детерминированный ответ по проверенным цитатам (внешняя LLM не настроена)"
      );
    }
    if (data.llm_error) {
      parts.push("Причина недоступности: " + data.llm_error);
    }
    if (data.answer_basis) {
      parts.push(String(data.answer_basis));
    }
    parts.forEach(function (part, index) {
      if (index > 0) {
        node.appendChild(document.createTextNode(" · "));
      }
      node.appendChild(document.createTextNode(part));
    });
  }

  function renderList(listId, items, renderItem) {
    var list = document.getElementById(listId);
    if (!list) {
      return;
    }
    list.textContent = "";
    items.forEach(function (item) {
      var li = document.createElement("li");
      renderItem(li, item);
      list.appendChild(li);
    });
  }

  var DERIVATION_STEP_KIND_LABELS = {
    quote: "Цитата учебника",
    ontology: "Факт онтологии",
    rule: "Правило",
    computation: "Вычисление",
    hypothesis: "Гипотеза",
    conclusion: "Вывод"
  };

  var DERIVATION_STATUS_LABELS = {
    proven: "доказано",
    partial: "частично подтверждено",
    not_proven: "не доказано"
  };

  function statementHas(statement, text) {
    return Boolean(text) && String(statement || "").indexOf(String(text)) !== -1;
  }

  function appendBookCitations(container, source, leadingComma, statement) {
    var any = false;
    if (source.textbook_page) {
      container.appendChild(
        document.createTextNode(leadingComma || any ? ", учебник, " : " · учебник, ")
      );
      appendLink(
        container,
        pageUrl(source.textbook_page),
        "с. " + source.textbook_page
      );
      if (source.textbook_quote && !statementHas(statement, source.textbook_quote)) {
        container.appendChild(
          document.createTextNode(" — «" + source.textbook_quote + "»")
        );
      }
      any = true;
    } else if (leadingComma && (source.page || source.quote)) {
      if (source.page) {
        container.appendChild(document.createTextNode(", "));
        appendLink(container, pageUrl(source.page), "с. " + source.page);
      }
      if (source.quote && !statementHas(statement, source.quote)) {
        container.appendChild(document.createTextNode(" — «" + source.quote + "»"));
      }
      any = true;
    }
    if (source.zommer_page) {
      container.appendChild(
        document.createTextNode(any ? "; Зоммер, " : " · Зоммер, ")
      );
      appendLink(
        container,
        zommerUrl(source.zommer_page),
        "с. " + source.zommer_page
      );
      if (source.zommer_quote && !statementHas(statement, source.zommer_quote)) {
        container.appendChild(
          document.createTextNode(" — «" + source.zommer_quote + "»")
        );
      }
    }
  }

  function renderDerivationSource(source, statement) {
    if (!source || typeof source !== "object") {
      return null;
    }
    var sourceType = String(source.type || "");
    var container = document.createElement("div");
    container.className = "derivation-source";
    if (sourceType === "textbook") {
      container.appendChild(document.createTextNode("Источник: учебник, "));
      appendLink(container, pageUrl(source.page), "с. " + source.page);
      if (source.card_id) {
        container.appendChild(
          document.createTextNode(" (карточка Wiki: " + source.card_id + ")")
        );
      }
      if (source.quote && !statementHas(statement, source.quote)) {
        container.appendChild(document.createTextNode(" — «" + source.quote + "»"));
      }
      return container;
    }
    if (sourceType === "zommer") {
      container.appendChild(document.createTextNode("Источник: Зоммер, "));
      appendLink(container, zommerUrl(source.page), "с. " + source.page);
      if (source.quote && !statementHas(statement, source.quote)) {
        container.appendChild(document.createTextNode(" — «" + source.quote + "»"));
      }
      return container;
    }
    if (sourceType === "ontology") {
      container.appendChild(document.createTextNode("Источник: онтология, "));
      var uri = String(source.uri || "");
      appendLink(container, ontologyUrl(uri), source.label || uri);
      if (source.predicate) {
        container.appendChild(document.createTextNode(" · " + source.predicate));
      }
      if (source.object_uri) {
        container.appendChild(document.createTextNode(" → "));
        appendLink(container, ontologyUrl(source.object_uri), source.object_uri);
      }
      if (source.value !== undefined && source.value !== null) {
        container.appendChild(document.createTextNode(" · " + source.value));
      }
      appendBookCitations(container, source, false, statement);
      return container;
    }
    if (sourceType === "rule") {
      container.appendChild(
        document.createTextNode("Источник: правило " + (source.rule_id || ""))
      );
      appendBookCitations(container, source, true, statement);
      return container;
    }
    if (sourceType === "computation") {
      container.textContent =
        "Источник: вычисление — " + String(source.details || "");
      return container;
    }
    if (sourceType === "derivation") {
      var premises = Array.isArray(source.premises) ? source.premises : [];
      container.textContent =
        "Источник: вывод из посылок " + premises.join(", ");
      return container;
    }
    if (sourceType === "hypothesis") {
      container.textContent =
        "Источник: гипотеза — " + String(source.reason || "");
      return container;
    }
    return null;
  }

  function renderDerivation(data) {
    var block = document.getElementById("answer-derivation-block");
    var meta = document.getElementById("answer-derivation-meta");
    var list = document.getElementById("answer-derivation-steps");
    if (!block || !meta || !list) {
      return;
    }
    var derivation = data && data.derivation;
    var steps =
      derivation && Array.isArray(derivation.steps) ? derivation.steps : [];
    steps = steps.filter(function (step) {
      return step && typeof step === "object" && step.kind !== "conclusion";
    });
    meta.textContent = "";
    list.textContent = "";
    if (!derivation || !steps.length) {
      block.hidden = true;
      return;
    }
    var status = String(derivation.status || "not_proven");
    var statusLabel = DERIVATION_STATUS_LABELS[status] || status;
    var metaParts = ["Статус: " + statusLabel + " (" + status + ")"];
    if (derivation.engine) {
      metaParts.push("Движок: " + derivation.engine);
    }
    if (derivation.reason) {
      metaParts.push(String(derivation.reason));
    }
    meta.textContent = metaParts.join(" · ");

    steps.forEach(function (step) {
      if (!step || typeof step !== "object") {
        return;
      }
      var li = document.createElement("li");
      li.className = "derivation-step";
      var header = document.createElement("div");
      header.className = "derivation-step-header";
      var kind = String(step.kind || "");
      var badge = document.createElement("span");
      badge.className = "badge derivation-kind";
      badge.textContent = DERIVATION_STEP_KIND_LABELS[kind] || kind;
      header.appendChild(badge);
      if (step.index !== undefined && step.index !== null) {
        header.appendChild(document.createTextNode(" Шаг " + step.index));
      }
      li.appendChild(header);

      var statement = document.createElement("div");
      statement.className = "derivation-statement";
      statement.textContent = String(step.statement || "");
      li.appendChild(statement);

      var premises = Array.isArray(step.premises) ? step.premises : [];
      if (premises.length) {
        var premisesNode = document.createElement("div");
        premisesNode.className = "derivation-premises";
        premisesNode.textContent = "Посылки: " + premises.join(", ");
        li.appendChild(premisesNode);
      }
      var sourceNode = renderDerivationSource(step.source, step.statement);
      if (sourceNode) {
        li.appendChild(sourceNode);
      }
      list.appendChild(li);
    });
    block.hidden = false;
  }

  function initChat() {
    var form = document.getElementById("chat-form");
    if (!form) {
      return;
    }
    var button = document.getElementById("ask-button");
    var statusNode = document.getElementById("chat-status");
    var panel = document.getElementById("answer-panel");

    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var questionInput = document.getElementById("question");
      var question = (questionInput.value || "").trim();
      if (!question) {
        statusNode.textContent = "Введите вопрос.";
        questionInput.focus();
        return;
      }
      button.disabled = true;
      statusNode.textContent = "Идёт поиск по учебнику и подготовка ответа…";
      panel.hidden = true;

      fetch("/api/ask", {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          "X-CSRF-Token": form.dataset.csrf || ""
        },
        body: JSON.stringify({ question: question })
      })
        .then(function (response) {
          return response.json().then(function (data) {
            return { ok: response.ok, status: response.status, data: data };
          });
        })
        .then(function (result) {
          if (!result.ok) {
            statusNode.textContent = result.data.error || "Не удалось получить ответ.";
            return;
          }
          var data = result.data;
          panel.hidden = false;
          var answered = data.status === "answered";
          setText("answer-heading", answered ? "Ответ" : "Ответ недостаточно подтверждён");
          setAnswerMeta(data);

          var answerText = answered
            ? (data.answer || "").trim()
            : (data.formatted || data.answer || "Недостаточно подтверждений в учебнике.");
          var definition = (data.definition || "").trim();
          var showDefinition =
            Boolean(definition) &&
            answerText.toLowerCase().indexOf(definition.toLowerCase()) === -1;
          setRichText("answer-definition", definition);
          showBlock("answer-definition-block", showDefinition);

          var shortAnswer = answered ? (data.short_answer || "").trim() : "";
          var showShortAnswer =
            data.backend !== "fast_path" &&
            Boolean(shortAnswer) &&
            shortAnswer !== answerText;
          setRichText("answer-short", shortAnswer);
          showBlock("answer-short-block", showShortAnswer);
          setText("answer-text-heading", showShortAnswer ? "Подробный ответ" : "Ответ");
          setRichText("answer-text", answerText);
          showBlock("answer-text-block", Boolean(answerText));

          var explanation = (data.explanation || "").trim();
          var showExplanation =
            Boolean(explanation) &&
            answerText.toLowerCase().indexOf(explanation.toLowerCase()) === -1;
          setRichText("answer-explanation", explanation);
          showBlock("answer-explanation-block", showExplanation);
          renderDerivation(data);

          var quotes = Array.isArray(data.quotes) ? data.quotes : [];
          var statements = Array.isArray(data.statements) ? data.statements : [];
          var derivationSteps =
            data && data.derivation && Array.isArray(data.derivation.steps)
              ? data.derivation.steps.filter(function (step) {
                  return step && typeof step === "object" && step.kind !== "conclusion";
                })
              : [];
          var hasDerivation = derivationSteps.length > 0;
          renderList("answer-statements", statements, function (li, statement) {
            li.appendChild(
              document.createTextNode("«" + (statement.text || "") + "»")
            );
            var pageLinks = Array.isArray(statement.page_links)
              ? statement.page_links
              : [];
            var ontologyLinks = Array.isArray(statement.ontology_links)
              ? statement.ontology_links
              : [];
            if (!pageLinks.length && !ontologyLinks.length) {
              return;
            }
            var links = document.createElement("div");
            links.className = "statement-links";
            if (pageLinks.length) {
              links.appendChild(
                document.createTextNode(
                  statement.source_type === "zommer" ? "Зоммер: " : "Учебник: "
                )
              );
              pageLinks.forEach(function (link, index) {
                if (index > 0) {
                  links.appendChild(document.createTextNode(", "));
                }
                appendLink(
                  links,
                  link.url || pageUrl(link.page),
                  link.label || "с. " + link.page
                );
              });
            }
            if (ontologyLinks.length) {
              if (pageLinks.length) {
                links.appendChild(document.createTextNode(" · "));
              }
              links.appendChild(document.createTextNode("Онтология: "));
              ontologyLinks.forEach(function (link, index) {
                if (index > 0) {
                  links.appendChild(document.createTextNode(", "));
                }
                appendLink(
                  links,
                  link.url || ontologyUrl(link.uri),
                  link.label || link.uri
                );
              });
            }
            li.appendChild(links);
          });
          showBlock("answer-statements-block", !hasDerivation && statements.length > 0);

          var relatedQuotes = Array.isArray(data.related_quotes)
            ? data.related_quotes
            : [];
          renderList("answer-related-quotes", relatedQuotes, function (li, quote) {
            li.appendChild(
              document.createTextNode("«" + (quote.text || "") + "» — ")
            );
            appendLink(
              li,
              quote.url || pageUrl(quote.page),
              "с. " + quote.page
            );
          });
          var relatedPages = Array.isArray(data.related_page_links)
            ? data.related_page_links
            : [];
          var relatedPagesNode = document.getElementById("answer-related-pages");
          if (relatedPagesNode) {
            relatedPagesNode.textContent = "";
            if (relatedPages.length) {
              relatedPagesNode.appendChild(
                document.createTextNode("Связанные страницы: ")
              );
              relatedPages.forEach(function (link, index) {
                if (index > 0) {
                  relatedPagesNode.appendChild(document.createTextNode(", "));
                }
                appendLink(
                  relatedPagesNode,
                  link.url || pageUrl(link.page),
                  link.label || "с. " + link.page
                );
              });
            }
          }
          showBlock(
            "answer-related-block",
            relatedQuotes.length > 0 || relatedPages.length > 0
          );

          var sources = Array.isArray(data.sources) ? data.sources : quotes;
          renderList("answer-sources", sources, function (li, source) {
            var isZommer = source.source_type === "zommer";
            li.appendChild(
              document.createTextNode(isZommer ? "Зоммер, " : "Учебник, ")
            );
            appendLink(
              li,
              source.url || (isZommer ? zommerUrl(source.page) : pageUrl(source.page)),
              "с. " + source.page
            );
            li.appendChild(
              document.createTextNode(": «" + (source.text || "") + "»")
            );
          });
          showBlock(
            "answer-sources-block",
            !hasDerivation && !statements.length && sources.length > 0
          );

          var uris = Array.isArray(data.ontology_uris) ? data.ontology_uris : [];
          var ontologyLinks = Array.isArray(data.ontology_links)
            ? data.ontology_links
            : uris.map(function (uri) {
                return { uri: uri, label: uri, url: ontologyUrl(uri) };
              });
          renderList("answer-ontology", ontologyLinks, function (li, link) {
            var href = link.url || ontologyUrl(link.uri);
            appendLink(li, href, link.label || link.uri);
            if (link.label && link.label !== link.uri) {
              li.appendChild(document.createTextNode(" "));
              var small = document.createElement("small");
              small.className = "muted";
              appendLink(small, href, link.uri);
              li.appendChild(small);
            }
          });
          showBlock(
            "answer-ontology-block",
            data.ontology_relevant !== false && ontologyLinks.length > 0
          );
          statusNode.textContent = answered ? "Ответ готов." : "Подтверждений в учебнике недостаточно.";
        })
        .catch(function () {
          statusNode.textContent = "Ошибка сети или сервера. Попробуйте ещё раз.";
        })
        .finally(function () {
          button.disabled = false;
        });
    });
  }

  function updateJobElement(element, job) {
    var statusNode = element.querySelector("[data-job-status]");
    if (statusNode) {
      statusNode.textContent = job.status;
      statusNode.className = "badge status-" + job.status;
    }
    var outputNode = element.querySelector("[data-job-output]");
    if (outputNode && Array.isArray(job.output)) {
      outputNode.textContent = job.output.join("\n");
      outputNode.scrollTop = outputNode.scrollHeight;
    }
  }

  function initJobs() {
    var elements = Array.prototype.slice.call(
      document.querySelectorAll("[data-job-id]")
    );
    if (!elements.length) {
      return;
    }
    var active = elements.filter(function (element) {
      var statusNode = element.querySelector("[data-job-status]");
      var status = statusNode ? statusNode.textContent.trim() : "";
      return status === "queued" || status === "running";
    });
    if (!active.length) {
      return;
    }
    var poll = function () {
      var stillActive = 0;
      active.forEach(function (element) {
        var jobId = element.dataset.jobId;
        var statusNode = element.querySelector("[data-job-status]");
        var status = statusNode ? statusNode.textContent.trim() : "";
        if (status !== "queued" && status !== "running") {
          return;
        }
        stillActive += 1;
        fetch("/admin/jobs/" + encodeURIComponent(jobId), {
          credentials: "same-origin"
        })
          .then(function (response) {
            if (!response.ok) {
              throw new Error("job status unavailable");
            }
            return response.json();
          })
          .then(function (job) {
            updateJobElement(element, job);
          })
          .catch(function () {
            // Keep polling silently; the server may be busy with the local index.
          });
      });
      if (stillActive === 0) {
        window.clearInterval(timer);
      }
    };
    var timer = window.setInterval(poll, 2500);
    poll();
  }

  function updateRelationTargetLink(row) {
    var select = row.querySelector("select[name^='relation_target_']");
    var link = row.querySelector("[data-relation-target-link]");
    if (!select || !link) {
      return;
    }
    var option = select.options[select.selectedIndex];
    if (option && option.value) {
      link.href = "/admin/wiki/" + encodeURIComponent(option.value);
      link.textContent = option.textContent;
      link.hidden = false;
    } else {
      link.hidden = true;
      link.textContent = "";
      link.removeAttribute("href");
    }
  }

  function initWikiRelationRows() {
    var containers = document.querySelectorAll("[data-relation-rows]");
    Array.prototype.forEach.call(containers, function (container) {
      var list = container.querySelector("[data-relation-list]");
      var addButton = container.querySelector("[data-add-relation]");
      var template = document.getElementById("relation-row-template");
      if (!list || !addButton || !template) {
        return;
      }
      Array.prototype.forEach.call(
        list.querySelectorAll("[data-relation-row]"),
        updateRelationTargetLink
      );
      var nextIndex = 0;
      Array.prototype.forEach.call(
        list.querySelectorAll("[name^='relation_predicate_']"),
        function (input) {
          var match = /_(\d+)$/.exec(input.getAttribute("name") || "");
          if (match) {
            nextIndex = Math.max(nextIndex, parseInt(match[1], 10) + 1);
          }
        }
      );
      addButton.addEventListener("click", function () {
        var fragment = template.content.cloneNode(true);
        var row = fragment.querySelector("[data-relation-row]");
        if (!row) {
          return;
        }
        var index = String(nextIndex);
        nextIndex += 1;
        var nodes = [row].concat(
          Array.prototype.slice.call(row.querySelectorAll("*"))
        );
        nodes.forEach(function (node) {
          ["id", "for", "name"].forEach(function (attr) {
            var value = node.getAttribute(attr);
            if (value && value.indexOf("__INDEX__") !== -1) {
              node.setAttribute(attr, value.replace(/__INDEX__/g, index));
            }
          });
        });
        list.appendChild(fragment);
        updateRelationTargetLink(row);
        var input = row.querySelector("input");
        if (input) {
          input.focus();
        }
      });
      list.addEventListener("change", function (event) {
        var target = event.target;
        if (!target || !target.name || target.name.indexOf("relation_target_") !== 0) {
          return;
        }
        var row = target;
        while (
          row &&
          row !== list &&
          row.getAttribute("data-relation-row") === null
        ) {
          row = row.parentElement;
        }
        if (row && row !== list) {
          updateRelationTargetLink(row);
        }
      });
      list.addEventListener("click", function (event) {
        var target = event.target;
        if (
          !target ||
          !target.getAttribute ||
          target.getAttribute("data-remove-relation") === null
        ) {
          return;
        }
        var row = target;
        while (
          row &&
          row !== list &&
          row.getAttribute("data-relation-row") === null
        ) {
          row = row.parentElement;
        }
        if (row && row !== list && row.parentElement === list) {
          row.remove();
        }
      });
    });
  }

  function initWikiOntologyLinks() {
    var textarea = document.getElementById("ontology_uris");
    var container = document.querySelector("[data-ontology-uri-links]");
    if (!textarea || !container) {
      return;
    }
    var list = container.querySelector(".uri-list");
    if (!list) {
      return;
    }
    var update = function () {
      var uris = textarea.value
        .split(/\r?\n/)
        .map(function (line) {
          return line.trim();
        })
        .filter(Boolean);
      list.textContent = "";
      uris.forEach(function (uri) {
        var li = document.createElement("li");
        var link = document.createElement("a");
        link.href = "/ontology?uri=" + encodeURIComponent(uri);
        link.textContent = uri;
        li.appendChild(link);
        list.appendChild(li);
      });
      container.hidden = uris.length === 0;
    };
    textarea.addEventListener("input", update);
  }

  document.addEventListener("DOMContentLoaded", function () {
    initChat();
    initJobs();
    initWikiRelationRows();
    initWikiOntologyLinks();
  });
})();
