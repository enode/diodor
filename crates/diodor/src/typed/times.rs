//! How many times TLC generates a successor for a condition.
//!
//! TLC branches on every disjunct and element of a condition in an action, so
//! `\A p \in S : \E m \in msgs : F(p, m)` generates one successor for each
//! choice of messages. Counting the choices avoids unrolling them.

use diodor_syntax::{Expr, ExprKind, OperatorKind, QuantifierBindings, QuantifierKind};

use super::compile::{Compiler, Place};
use super::expr::Joined;
use super::graph::{Arith, Node, Op};
use super::scope::{Binding, Callee, define, find};
use super::value::Val;
use super::{Decline, Result};

/// Largest count that is followed. The sum over a search then fits a word.
pub(super) const MAX_TIMES: u64 = 1 << 31;

/// A count for each state, and the largest one possible.
#[derive(Clone, Copy, Debug)]
pub(super) struct Times {
    pub(super) node: Node,
    most: u64,
}

impl Times {
    /// Checked after every step, so that a product never wraps.
    const fn followed(self) -> Result<Self> {
        if self.most > MAX_TIMES {
            return Err(Decline("condition that holds in very many ways"));
        }
        Ok(self)
    }
}

impl<'m, 'p> Compiler<'m, 'p, '_> {
    /// Count the ways in which `expr`, which assigns nothing, holds.
    pub(super) fn times(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Times> {
        self.enter()?;
        let times = self.times_here(expr, at)?;
        self.leave();
        times.followed()
    }

    fn times_here(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Times> {
        match &expr.kind {
            ExprKind::Group(inner) => self.times(inner, at),
            ExprKind::Let { definitions, body } => {
                let scope = define(definitions, &at.scope)?;
                self.times(body, &at.within(scope))
            }
            ExprKind::Junction { kind, items } => {
                let items: Vec<_> = items.iter().map(|item| &item.operand).collect();
                self.times_all(*kind == OperatorKind::And, &items, at)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if matches!(operator.kind, OperatorKind::And | OperatorKind::Or) => {
                self.times_all(operator.kind == OperatorKind::And, &[left, right], at)
            }
            ExprKind::Binary {
                left,
                operator,
                right,
            } if operator.kind == OperatorKind::Implies => {
                self.times_either(left, (right, None), at)
            }
            ExprKind::If {
                condition,
                then_branch,
                else_branch,
            } => self.times_either(condition, (then_branch, Some(else_branch)), at),
            ExprKind::Quantifier {
                kind: kind @ (QuantifierKind::ForAll | QuantifierKind::Exists),
                bindings: QuantifierBindings::Bounded(bounds),
                body,
            } => {
                let rows = self.rows(bounds, at)?;
                self.times_rows(*kind == QuantifierKind::ForAll, rows, body, at)
            }
            ExprKind::GlobalCall {
                name, arguments, ..
            }
            | ExprKind::Call { name, arguments } => match self.callee(name.text, &at.scope)? {
                Callee::Body {
                    parameters,
                    body,
                    scope,
                } => {
                    let scope = self.pass(&parameters, arguments, &scope, &at.scope)?;
                    self.times(body, &at.within(scope))
                }
                Callee::Standard(_) => self.once(expr, at),
            },
            ExprKind::Identifier(name) => {
                match find(&at.scope, name).map(|frame| frame.binding.clone()) {
                    Some(Binding::Lazy(lazy)) if !self.evaluated_first(&lazy) => {
                        self.times(lazy.expr, &at.within(lazy.scope))
                    }
                    _ => self.once(expr, at),
                }
            }
            ExprKind::GlobalRead { .. } | ExprKind::Case { .. } => {
                Err(Decline("branches in a universal quantifier"))
            }
            _ => self.once(expr, at),
        }
    }

    /// Without a second branch, the condition holds once where it isn't met.
    fn times_either(
        &mut self,
        condition: &'m Expr<'p>,
        (yes, no): (&'m Expr<'p>, Option<&'m Expr<'p>>),
        at: &Place<'m, 'p>,
    ) -> Result<Times> {
        let condition = self.condition(condition, at)?;
        let yes = self.assuming(condition, true, |this| this.times(yes, at))?;
        let no = match no {
            Some(no) => self.assuming(condition, false, |this| this.times(no, at))?,
            None => self.constant_times(1),
        };
        Ok(Times {
            node: self.build.graph.select(condition, yes.node, no.node),
            most: yes.most.max(no.most),
        })
    }

    fn once(&mut self, expr: &'m Expr<'p>, at: &Place<'m, 'p>) -> Result<Times> {
        let condition = self.condition(expr, at)?;
        let (one, none) = (self.build.graph.int(1), self.build.graph.int(0));
        Ok(Times {
            node: self.build.graph.select(condition, one, none),
            most: 1,
        })
    }

    fn times_all(
        &mut self,
        every: bool,
        items: &[&'m Expr<'p>],
        at: &Place<'m, 'p>,
    ) -> Result<Times> {
        let mut total = self.constant_times(u64::from(every));
        for item in items {
            let next = self.times(item, at)?;
            total = if every {
                self.product_times(total, next)
            } else {
                self.sum_times(total, next)
            }
            .followed()?;
        }
        Ok(total)
    }

    fn times_rows(
        &mut self,
        every: bool,
        Joined { rows, failure, .. }: Joined<'m, 'p>,
        body: &'m Expr<'p>,
        at: &Place<'m, 'p>,
    ) -> Result<Times> {
        let absent = self.constant_times(u64::from(every));
        let (mut total, mut fails) = (absent, failure);
        for row in rows {
            let times = self.assuming(row.present, true, |this| {
                this.times(body, &at.within(row.scope))
            })?;
            let here = Times {
                node: self
                    .build
                    .graph
                    .select(row.present, times.node, absent.node),
                most: times.most.max(absent.most),
            };
            // TLC can visit the elements in another order.
            let failure = self.build.failure(&Val::Truth(here.node));
            fails = self.build.either_failure(fails, failure);
            total = if every {
                self.product_times(total, here)
            } else {
                self.sum_times(total, here)
            }
            .followed()?;
        }
        total.node = self.build.guarded_node(fails, total.node);
        Ok(total)
    }

    fn constant_times(&mut self, times: u64) -> Times {
        Times {
            node: self.build.graph.constant(times.into()),
            most: times,
        }
    }

    fn sum_times(&mut self, a: Times, b: Times) -> Times {
        let graph = &mut self.build.graph;
        let node = match (graph.known(a.node), graph.known(b.node)) {
            (Some(x), Some(y)) => graph.constant(x + y),
            (Some(0), _) => b.node,
            (_, Some(0)) => a.node,
            _ => graph.add(Op::Arith(Arith::Add, a.node, b.node, false)),
        };
        Times {
            node,
            most: a.most.saturating_add(b.most),
        }
    }

    /// `b` is evaluated only where `a` holds.
    fn product_times(&mut self, a: Times, b: Times) -> Times {
        let graph = &mut self.build.graph;
        let node = match graph.known(a.node) {
            Some(0) => a.node,
            Some(1) => b.node,
            _ => {
                let none = graph.int(0);
                let fails = graph.eq(a.node, none);
                let product = if graph.known(b.node) == Some(1) {
                    a.node
                } else {
                    graph.add(Op::Arith(Arith::Mul, a.node, b.node, false))
                };
                graph.select(fails, none, product)
            }
        };
        Times {
            node,
            most: a.most.saturating_mul(b.most),
        }
    }
}
